from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from src.engine.rchd import jsd_map, normalized_entropy, stable_normalize_probs
from src.engine.rchd_v2 import (
    RCHDTeacherProviderV2,
    build_boundary_soft_mask,
    checkpoint_fingerprint,
    extract_logits,
    load_v2_temperatures,
    masked_mean,
    relative_image_path,
    resize_logits,
)


TEACHER_LOGIT_KEYS = (
    "local_original",
    "local_hflip",
    "local_vflip",
    "global_original",
    "global_hflip",
    "global_vflip",
)

UTILITY_BINS = (
    (-1.0, -0.5),
    (-0.5, 0.0),
    (0.0, 0.25),
    (0.25, 0.5),
    (0.5, 0.75),
    (0.75, 1.000001),
)


class RCHDTeacherProviderV3(RCHDTeacherProviderV2):
    """RCHD-v3 teacher provider.

    The online path is inherited from v2 because it already guarantees frozen
    local/global teachers and inverse-flip aligned logits. Cache validation adds
    v3 metadata checks when the fields are present.
    """

    cache_version = "csur_cbnt_logits_v1"
    rchd_version = "RCHD-v3"

    def _validate_cache_payload(self, payload: Mapping[str, Any], image_path: str | Path) -> None:
        super()._validate_cache_payload(payload, image_path)
        if not self.validate_cache:
            return
        metadata = payload.get("metadata", {})
        version = metadata.get("rchd_version")
        cache_version = metadata.get("cache_version")
        if version is not None and str(version) != self.rchd_version:
            raise ValueError(f"teacher cache RCHD version mismatch: {version} vs {self.rchd_version}")
        if cache_version is not None and str(cache_version) != self.cache_version:
            raise ValueError(f"teacher cache version mismatch: {cache_version} vs {self.cache_version}")


def softmax_temperature(logits: torch.Tensor, temperature: float, eps: float = 1e-8) -> torch.Tensor:
    return torch.softmax(logits / max(float(temperature), eps), dim=1)


def one_hot_target(target: torch.Tensor, num_classes: int, ignore_index: int) -> torch.Tensor:
    safe = target.long().clone()
    safe[safe == int(ignore_index)] = 0
    return F.one_hot(safe, num_classes=int(num_classes)).permute(0, 3, 1, 2).float()


def cosine_utility(g_sup: torch.Tensor, g_kd: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    dot = (g_sup * g_kd).sum(dim=1)
    denom = g_sup.square().sum(dim=1).sqrt() * g_kd.square().sum(dim=1).sqrt()
    return (dot / denom.clamp_min(eps)).clamp(-1.0, 1.0)


def stability_from_probs(
    p_orig: torch.Tensor,
    p_h: torch.Tensor,
    p_v: torch.Tensor,
    mode: str,
    beta_e: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mode = str(mode or "average_hv").lower()
    if mode == "disabled":
        e = torch.zeros_like(p_orig[:, 0])
    elif mode == "horizontal_only":
        e = jsd_map(p_orig, p_h, eps=eps)
    elif mode == "vertical_only":
        e = jsd_map(p_orig, p_v, eps=eps)
    elif mode == "random_one":
        e = jsd_map(p_orig, p_h if random.random() < 0.5 else p_v, eps=eps)
    else:
        e = 0.5 * jsd_map(p_orig, p_h, eps=eps) + 0.5 * jsd_map(p_orig, p_v, eps=eps)
    s = torch.exp(-float(beta_e) * e).clamp(0.0, 1.0)
    return e.detach(), s.detach()


class DynamicConfusionForCBNT(nn.Module):
    def __init__(self, num_classes: int, rho: float = 0.9):
        super().__init__()
        self.num_classes = int(num_classes)
        self.rho = float(rho)
        self.register_buffer("graph", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float32))

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> None:
        pred = logits.detach().argmax(dim=1).long()
        valid = target != int(ignore_index)
        if valid.sum() == 0:
            return
        y_true = target[valid].long().view(-1)
        y_pred = pred[valid].long().view(-1)
        keep = (y_true >= 0) & (y_true < self.num_classes) & (y_pred >= 0) & (y_pred < self.num_classes)
        if keep.sum() == 0:
            return
        idx = y_true[keep] * self.num_classes + y_pred[keep]
        counts = torch.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(
            self.num_classes, self.num_classes
        ).to(device=self.graph.device, dtype=self.graph.dtype)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        counts.fill_diagonal_(0.0)
        row_sum = counts.sum(dim=1, keepdim=True)
        current = torch.where(row_sum > 0, counts / row_sum.clamp_min(1.0), torch.zeros_like(counts))
        active = (row_sum.squeeze(1) > 0).float().view(-1, 1)
        updated = self.rho * self.graph + (1.0 - self.rho) * current
        self.graph.copy_(torch.where(active > 0, updated, self.graph))
        self.graph.fill_diagonal_(0.0)
        self.graph.clamp_(min=0.0)

    @torch.no_grad()
    def pair_weight_matrix(
        self,
        gamma: float,
        max_pair_weight: float,
        use_dynamic: bool,
    ) -> torch.Tensor:
        weights = torch.ones_like(self.graph)
        if not use_dynamic:
            weights.fill_diagonal_(0.0)
            return weights
        sym = 0.5 * (self.graph + self.graph.t())
        sym.fill_diagonal_(0.0)
        max_val = sym.max().clamp_min(1e-8)
        weights = 1.0 + float(gamma) * (sym / max_val)
        weights = weights.clamp(1.0, float(max_pair_weight))
        weights.fill_diagonal_(0.0)
        return weights

    @torch.no_grad()
    def save(self, output_dir: str | Path, epoch: int, class_names: Sequence[str], pair_weights: torch.Tensor) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        graph = self.graph.detach().float().cpu().numpy()
        weights = pair_weights.detach().float().cpu().numpy()
        np.save(out / f"v3_confusion_graph_epoch_{int(epoch):03d}.npy", graph)
        np.save(out / f"v3_pair_weights_epoch_{int(epoch):03d}.npy", weights)
        with open(out / f"v3_confusion_graph_epoch_{int(epoch):03d}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_name", *class_names])
            for idx, row in enumerate(graph.tolist()):
                writer.writerow([class_names[idx], *[f"{v:.8f}" for v in row]])
        with open(out / f"v3_pair_weights_epoch_{int(epoch):03d}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_a", "class_b", "pair_weight"])
            for a in range(self.num_classes):
                for b in range(self.num_classes):
                    if a != b:
                        writer.writerow([class_names[a], class_names[b], f"{weights[a, b]:.8f}"])
        try:
            import cv2

            scaled = graph / max(float(graph.max()), 1e-8)
            heat = (scaled * 255.0).clip(0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(str(out / "v3_confusion_graph_latest.png"), heat)
        except Exception:
            pass


def _edge_candidates_for_sample(
    target_2d: torch.Tensor,
    ignore_index: int,
    half_length: int,
    step: float,
) -> Tuple[List[Tuple[float, float, float, float, int, int]], int]:
    h, w = int(target_2d.shape[0]), int(target_2d.shape[1])
    tgt = target_2d.detach().cpu()
    candidates: List[Tuple[float, float, float, float, int, int]] = []
    skipped = 0

    def add_candidate(cx: float, cy: float, nx: float, ny: float, a: int, b: int) -> None:
        nonlocal skipped
        if a == b or a == int(ignore_index) or b == int(ignore_index) or a < 0 or b < 0:
            skipped += 1
            return
        x_min = cx - half_length * step * abs(nx)
        x_max = cx + half_length * step * abs(nx)
        y_min = cy - half_length * step * abs(ny)
        y_max = cy + half_length * step * abs(ny)
        if x_min < 0 or x_max > (w - 1) or y_min < 0 or y_max > (h - 1):
            skipped += 1
            return
        candidates.append((cx, cy, nx, ny, int(a), int(b)))

    if w > 1:
        left = tgt[:, :-1]
        right = tgt[:, 1:]
        mask = (left != right) & (left != int(ignore_index)) & (right != int(ignore_index))
        ys, xs = torch.nonzero(mask, as_tuple=True)
        for y, x in zip(ys.tolist(), xs.tolist()):
            add_candidate(float(x) + 0.5, float(y), 1.0, 0.0, int(left[y, x]), int(right[y, x]))
    if h > 1:
        top = tgt[:-1, :]
        bottom = tgt[1:, :]
        mask = (top != bottom) & (top != int(ignore_index)) & (bottom != int(ignore_index))
        ys, xs = torch.nonzero(mask, as_tuple=True)
        for y, x in zip(ys.tolist(), xs.tolist()):
            add_candidate(float(x), float(y) + 0.5, 0.0, 1.0, int(top[y, x]), int(bottom[y, x]))
    return candidates, skipped


def sample_boundary_geometry(
    target: torch.Tensor,
    ignore_index: int,
    num_classes: int,
    half_length: int,
    step: float,
    max_samples: int,
    stratified: bool = True,
) -> Dict[str, Any]:
    device = target.device
    all_by_pair: DefaultDict[Tuple[int, int], List[Tuple[int, float, float, float, float, int, int]]] = defaultdict(list)
    skipped = 0
    for batch_idx in range(int(target.shape[0])):
        candidates, skipped_i = _edge_candidates_for_sample(target[batch_idx], ignore_index, half_length, step)
        skipped += skipped_i
        for item in candidates:
            cx, cy, nx, ny, a, b = item
            if 0 <= a < num_classes and 0 <= b < num_classes:
                all_by_pair[(a, b)].append((batch_idx, cx, cy, nx, ny, a, b))
            else:
                skipped += 1

    if not all_by_pair:
        empty_l = 2 * int(half_length) + 1
        return {
            "batch_idx": torch.empty(0, dtype=torch.long, device=device),
            "coords": torch.empty(0, empty_l, 2, dtype=torch.float32, device=device),
            "class_a": torch.empty(0, dtype=torch.long, device=device),
            "class_b": torch.empty(0, dtype=torch.long, device=device),
            "pair_counts": {},
            "skipped": int(skipped),
        }

    selected: List[Tuple[int, float, float, float, float, int, int]] = []
    pairs = list(all_by_pair.keys())
    if stratified:
        quota = max(1, int(max_samples) // max(1, len(pairs)))
        leftovers: List[Tuple[int, float, float, float, float, int, int]] = []
        for pair in pairs:
            vals = all_by_pair[pair]
            random.shuffle(vals)
            selected.extend(vals[:quota])
            leftovers.extend(vals[quota:])
        if len(selected) < int(max_samples):
            random.shuffle(leftovers)
            selected.extend(leftovers[: int(max_samples) - len(selected)])
        selected = selected[: int(max_samples)]
    else:
        flat = [item for vals in all_by_pair.values() for item in vals]
        random.shuffle(flat)
        selected = flat[: int(max_samples)]

    offsets = torch.arange(-int(half_length), int(half_length) + 1, device=device, dtype=torch.float32) * float(step)
    batch_idx = torch.tensor([s[0] for s in selected], dtype=torch.long, device=device)
    cx = torch.tensor([s[1] for s in selected], dtype=torch.float32, device=device).unsqueeze(1)
    cy = torch.tensor([s[2] for s in selected], dtype=torch.float32, device=device).unsqueeze(1)
    nx = torch.tensor([s[3] for s in selected], dtype=torch.float32, device=device).unsqueeze(1)
    ny = torch.tensor([s[4] for s in selected], dtype=torch.float32, device=device).unsqueeze(1)
    class_a = torch.tensor([s[5] for s in selected], dtype=torch.long, device=device)
    class_b = torch.tensor([s[6] for s in selected], dtype=torch.long, device=device)
    xs = cx + offsets.view(1, -1) * nx
    ys = cy + offsets.view(1, -1) * ny
    coords = torch.stack([xs, ys], dim=-1)
    pair_counts: Dict[str, int] = {}
    for a, b in zip(class_a.detach().cpu().tolist(), class_b.detach().cpu().tolist()):
        key = f"{int(a)}->{int(b)}"
        pair_counts[key] = pair_counts.get(key, 0) + 1
    return {
        "batch_idx": batch_idx,
        "coords": coords,
        "class_a": class_a,
        "class_b": class_b,
        "pair_counts": pair_counts,
        "skipped": int(skipped),
    }


def sample_profiles(probs: torch.Tensor, geom: Mapping[str, torch.Tensor]) -> torch.Tensor:
    batch_idx = geom["batch_idx"]
    coords = geom["coords"]
    n = int(batch_idx.numel())
    c = int(probs.shape[1])
    l = int(coords.shape[1]) if n > 0 else 0
    if n == 0:
        return probs.new_zeros((0, c, l))
    h, w = int(probs.shape[-2]), int(probs.shape[-1])
    profiles = probs.new_zeros((n, c, l))
    for b in torch.unique(batch_idx).tolist():
        mask = batch_idx == int(b)
        idx = torch.nonzero(mask, as_tuple=False).view(-1)
        xy = coords[idx]
        grid_x = xy[..., 0] / max(w - 1, 1) * 2.0 - 1.0
        grid_y = xy[..., 1] / max(h - 1, 1) * 2.0 - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        sampled = F.grid_sample(
            probs[int(b) : int(b) + 1],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)
        profiles[idx] = sampled.permute(1, 0, 2)
    return profiles


def boundary_transport_w1(
    student_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    geom: Mapping[str, Any],
    pair_weights: torch.Tensor,
    sampling_step: float,
    mass_min: float,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    batch_idx = geom["batch_idx"]
    if int(batch_idx.numel()) == 0:
        return student_probs.sum() * 0.0, {
            "valid_count": 0,
            "skipped_count": int(geom.get("skipped", 0)),
            "mean_w1": 0.0,
            "weighted_mean_w1": 0.0,
            "pair_counts": {},
            "pair_w1_sums": {},
        }
    s_prof = sample_profiles(student_probs, geom)
    t_prof = sample_profiles(teacher_probs.detach(), geom).detach()
    a = geom["class_a"].long()
    b = geom["class_b"].long()
    rows = torch.arange(int(a.numel()), device=student_probs.device)
    s_a = s_prof[rows, a]
    s_b = s_prof[rows, b]
    t_a = t_prof[rows, a]
    t_b = t_prof[rows, b]
    s_ab_a = s_a / (s_a + s_b).clamp_min(eps)
    t_ab_a = t_a / (t_a + t_b).clamp_min(eps)
    v_s = 4.0 * s_ab_a * (1.0 - s_ab_a)
    v_t = 4.0 * t_ab_a * (1.0 - t_ab_a)
    mass_s = v_s.sum(dim=1)
    mass_t = v_t.sum(dim=1)
    valid = (mass_s > float(mass_min)) & (mass_t > float(mass_min))
    if valid.sum() == 0:
        return student_probs.sum() * 0.0, {
            "valid_count": 0,
            "skipped_count": int(geom.get("skipped", 0)) + int(valid.numel()),
            "mean_w1": 0.0,
            "weighted_mean_w1": 0.0,
            "pair_counts": {},
            "pair_w1_sums": {},
        }
    pi_s = v_s[valid] / mass_s[valid].unsqueeze(1).clamp_min(eps)
    pi_t = v_t[valid] / mass_t[valid].unsqueeze(1).clamp_min(eps)
    w1 = (torch.cumsum(pi_s, dim=1) - torch.cumsum(pi_t, dim=1)).abs().sum(dim=1) * float(sampling_step)
    a_v = a[valid]
    b_v = b[valid]
    sample_weights = pair_weights.to(student_probs.device)[a_v, b_v].float().clamp_min(1e-6)
    loss = (w1 * sample_weights).sum() / sample_weights.sum().clamp_min(eps)
    pair_counts: Dict[str, int] = {}
    pair_w1_sums: Dict[str, float] = {}
    for ai, bi, wi in zip(a_v.detach().cpu().tolist(), b_v.detach().cpu().tolist(), w1.detach().cpu().tolist()):
        key = f"{int(ai)}->{int(bi)}"
        pair_counts[key] = pair_counts.get(key, 0) + 1
        pair_w1_sums[key] = pair_w1_sums.get(key, 0.0) + float(wi)
    return loss, {
        "valid_count": int(valid.sum().item()),
        "skipped_count": int(geom.get("skipped", 0)) + int((~valid).sum().item()),
        "mean_w1": float(w1.detach().mean().item()),
        "weighted_mean_w1": float(loss.detach().item()),
        "pair_counts": pair_counts,
        "pair_w1_sums": pair_w1_sums,
    }


class RCHDLossV3(nn.Module):
    requires_rchd_v3_teacher = True
    deployment_student_only = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        class_names: Optional[Sequence[str]] = None,
        lambda_ce: float = 1.0,
        lambda_csur: float = 0.3,
        lambda_cbnt: float = 0.1,
        temperature: float = 2.0,
        boundary_temperature: float = 1.0,
        beta_e: float = 2.0,
        utility_threshold: float = 0.0,
        filter_negative_utility: bool = True,
        routing_mode: str = "csur",
        stability_mode: str = "average_hv",
        enable_stability: bool = True,
        enable_cbnt: bool = True,
        enable_confusion_weighting: bool = True,
        csur_warmup_epochs: int = 5,
        cbnt_warmup_epochs: int = 10,
        confusion_warmup_epochs: int = 10,
        confusion_ema: float = 0.9,
        confusion_gamma: float = 1.0,
        max_pair_weight: float = 3.0,
        normal_half_length: int = 5,
        normal_sampling_step: float = 1.0,
        max_boundary_samples_per_batch: int = 512,
        boundary_mass_min: float = 1e-4,
        stratified_boundary_sampling: bool = True,
        virtual_eta: float = 0.1,
        class_weights: Optional[Sequence[float]] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = [str(v) for v in (class_names or [str(i) for i in range(self.num_classes)])]
        self.lambda_ce = float(lambda_ce)
        self.lambda_csur = float(lambda_csur)
        self.lambda_cbnt = float(lambda_cbnt)
        self.temperature = float(temperature)
        self.boundary_temperature = float(boundary_temperature)
        self.beta_e = float(beta_e)
        self.utility_threshold = float(utility_threshold)
        self.filter_negative_utility = bool(filter_negative_utility)
        self.routing_mode = str(routing_mode).lower()
        self.stability_mode = str(stability_mode).lower()
        self.enable_stability = bool(enable_stability)
        self.enable_cbnt = bool(enable_cbnt)
        self.enable_confusion_weighting = bool(enable_confusion_weighting)
        self.csur_warmup_epochs = int(csur_warmup_epochs)
        self.cbnt_warmup_epochs = int(cbnt_warmup_epochs)
        self.confusion_warmup_epochs = int(confusion_warmup_epochs)
        self.confusion_gamma = float(confusion_gamma)
        self.max_pair_weight = float(max_pair_weight)
        self.normal_half_length = int(normal_half_length)
        self.normal_sampling_step = float(normal_sampling_step)
        self.max_boundary_samples_per_batch = int(max_boundary_samples_per_batch)
        self.boundary_mass_min = float(boundary_mass_min)
        self.stratified_boundary_sampling = bool(stratified_boundary_sampling)
        self.virtual_eta = float(virtual_eta)
        self.eps = float(eps)
        self.current_epoch = 0
        self.confusion_state = DynamicConfusionForCBNT(self.num_classes, rho=float(confusion_ema))
        if class_weights is not None:
            if len(class_weights) != self.num_classes:
                raise ValueError("class_weights length must equal num_classes")
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None
        self._register_epoch_buffers()

    def _register_epoch_buffers(self) -> None:
        self.register_buffer("utility_counts", torch.zeros(2, len(UTILITY_BINS), dtype=torch.float64))
        self.register_buffer("utility_correct", torch.zeros(2, len(UTILITY_BINS), dtype=torch.float64))
        self.register_buffer("utility_approx_improve", torch.zeros(2, len(UTILITY_BINS), dtype=torch.float64))
        self.register_buffer("utility_virtual_ce_change", torch.zeros(2, len(UTILITY_BINS), dtype=torch.float64))
        self.register_buffer("boundary_binary_counts", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("boundary_region_confmat", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float64))
        self.register_buffer("interior_region_confmat", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float64))
        self._pair_count_epoch: Dict[str, int] = {}
        self._pair_w1_epoch: Dict[str, float] = {}
        self._pair_skipped_epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _lambda_csur_current(self) -> float:
        if self.lambda_csur <= 0:
            return 0.0
        if self.csur_warmup_epochs <= 0:
            return self.lambda_csur
        progress = min(max(float(self.current_epoch - 1), 0.0) / float(self.csur_warmup_epochs), 1.0)
        return self.lambda_csur * progress

    def _lambda_cbnt_current(self) -> float:
        if self.lambda_cbnt <= 0 or not self.enable_cbnt:
            return 0.0
        if self.current_epoch <= self.cbnt_warmup_epochs:
            return 0.0
        return self.lambda_cbnt

    def _use_confusion_weighting(self) -> bool:
        return bool(self.enable_confusion_weighting and self.current_epoch > self.confusion_warmup_epochs)

    def _safe_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return F.cross_entropy(logits, target.long(), weight=weight, ignore_index=self.ignore_index)

    def _get_logit(self, teacher_info: Mapping[str, Any], key: str, size: Tuple[int, int]) -> torch.Tensor:
        source = teacher_info.get("logits", teacher_info)
        if key not in source:
            raise KeyError(f"RCHD-v3 teacher_info missing key: {key}")
        return resize_logits(source[key], size)

    def _teacher_probs(self, teacher_info: Mapping[str, Any], size: Tuple[int, int], temperature: float) -> Dict[str, torch.Tensor]:
        return {key: softmax_temperature(self._get_logit(teacher_info, key, size), temperature, eps=self.eps).detach() for key in TEACHER_LOGIT_KEYS}

    def _routing_state(self, student_logits: torch.Tensor, target: torch.Tensor, teacher_probs_t: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        valid = target != self.ignore_index
        onehot = one_hot_target(target, self.num_classes, self.ignore_index).to(student_logits.device)
        p_s = torch.softmax(student_logits, dim=1).detach()
        p_s_t = torch.softmax(student_logits / max(self.temperature, self.eps), dim=1).detach()
        q_l = stable_normalize_probs(teacher_probs_t["local_original"], eps=self.eps).detach()
        q_g = stable_normalize_probs(teacher_probs_t["global_original"], eps=self.eps).detach()
        if self.enable_stability and self.stability_mode != "disabled":
            e_l, s_l = stability_from_probs(q_l, teacher_probs_t["local_hflip"], teacher_probs_t["local_vflip"], self.stability_mode, self.beta_e, eps=self.eps)
            e_g, s_g = stability_from_probs(q_g, teacher_probs_t["global_hflip"], teacher_probs_t["global_vflip"], self.stability_mode, self.beta_e, eps=self.eps)
        else:
            e_l = torch.zeros_like(target, dtype=student_logits.dtype)
            e_g = torch.zeros_like(e_l)
            s_l = torch.ones_like(e_l)
            s_g = torch.ones_like(e_l)

        mode = self.routing_mode
        g_sup = (p_s - onehot).detach()
        g_kd_l = (p_s_t - q_l).detach()
        g_kd_g = (p_s_t - q_g).detach()
        u_l = cosine_utility(g_sup, g_kd_l, eps=self.eps).detach()
        u_g = cosine_utility(g_sup, g_kd_g, eps=self.eps).detach()

        if mode in {"equal", "equal_kd"}:
            h_l = torch.ones_like(u_l)
            h_g = torch.ones_like(u_g)
            gate = torch.ones_like(u_l)
        elif mode in {"confidence", "confidence_stability", "traditional"}:
            conf_l = (1.0 - normalized_entropy(q_l, eps=self.eps)).clamp(0.0, 1.0)
            conf_g = (1.0 - normalized_entropy(q_g, eps=self.eps)).clamp(0.0, 1.0)
            h_l = conf_l * s_l
            h_g = conf_g * s_g
            gate = torch.maximum(h_l, h_g).clamp(0.0, 1.0)
        else:
            if self.filter_negative_utility:
                h_l = F.relu(u_l - self.utility_threshold) * s_l
                h_g = F.relu(u_g - self.utility_threshold) * s_g
            else:
                h_l = ((u_l + 1.0) * 0.5).clamp(0.0, 1.0) * s_l
                h_g = ((u_g + 1.0) * 0.5).clamp(0.0, 1.0) * s_g
            gate = torch.maximum(h_l, h_g).clamp(0.0, 1.0)
        h_sum = h_l + h_g
        a_l = torch.where(h_sum > self.eps, h_l / h_sum.clamp_min(self.eps), torch.full_like(h_l, 0.5))
        a_g = torch.where(h_sum > self.eps, h_g / h_sum.clamp_min(self.eps), torch.full_like(h_g, 0.5))
        gate = torch.where(valid, gate, torch.zeros_like(gate))
        if mode not in {"equal", "equal_kd"}:
            gate = torch.where(h_sum > self.eps, gate, torch.zeros_like(gate))
        q = stable_normalize_probs(a_l.unsqueeze(1) * q_l + a_g.unsqueeze(1) * q_g, eps=self.eps).detach()
        return {
            "valid": valid,
            "p_s": p_s,
            "p_s_t": p_s_t,
            "q_local": q_l,
            "q_global": q_g,
            "q_fused": q,
            "g_sup": g_sup,
            "g_kd_local": g_kd_l,
            "g_kd_global": g_kd_g,
            "utility_local": u_l,
            "utility_global": u_g,
            "stability_local": s_l.detach(),
            "stability_global": s_g.detach(),
            "stability_jsd_local": e_l.detach(),
            "stability_jsd_global": e_g.detach(),
            "route_local": a_l.detach(),
            "route_global": a_g.detach(),
            "csur_gate": gate.detach(),
        }

    def _csur_loss(self, student_logits: torch.Tensor, target: torch.Tensor, state: Mapping[str, torch.Tensor]) -> torch.Tensor:
        valid = (target != self.ignore_index).float()
        weights = valid * state["csur_gate"].float()
        if weights.sum() <= 0:
            return student_logits.sum() * 0.0
        t = max(self.temperature, self.eps)
        logp = F.log_softmax(student_logits / t, dim=1)
        kl = F.kl_div(logp, state["q_fused"], reduction="none").sum(dim=1)
        return (kl * weights).sum() / weights.sum().clamp_min(self.eps) * (t * t)

    def _cbnt_loss(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_probs_boundary: Mapping[str, torch.Tensor],
        state: Mapping[str, torch.Tensor],
        pair_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        geom = sample_boundary_geometry(
            target=target,
            ignore_index=self.ignore_index,
            num_classes=self.num_classes,
            half_length=self.normal_half_length,
            step=self.normal_sampling_step,
            max_samples=self.max_boundary_samples_per_batch,
            stratified=self.stratified_boundary_sampling,
        )
        student_probs_b = torch.softmax(student_logits / max(self.boundary_temperature, self.eps), dim=1)
        q_l_b = stable_normalize_probs(teacher_probs_boundary["local_original"], eps=self.eps)
        q_g_b = stable_normalize_probs(teacher_probs_boundary["global_original"], eps=self.eps)
        q_fused_b = stable_normalize_probs(
            state["route_local"].unsqueeze(1) * q_l_b + state["route_global"].unsqueeze(1) * q_g_b,
            eps=self.eps,
        ).detach()
        return boundary_transport_w1(
            student_probs=student_probs_b,
            teacher_probs=q_fused_b,
            geom=geom,
            pair_weights=pair_weights,
            sampling_step=self.normal_sampling_step,
            mass_min=self.boundary_mass_min,
            eps=self.eps,
        )

    @torch.no_grad()
    def _update_utility_bins(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        state: Mapping[str, torch.Tensor],
    ) -> None:
        valid = state["valid"].bool()
        if valid.sum() == 0:
            return
        teacher_preds = [state["q_local"].argmax(dim=1), state["q_global"].argmax(dim=1)]
        utils = [state["utility_local"], state["utility_global"]]
        g_kds = [state["g_kd_local"], state["g_kd_global"]]
        g_sup = state["g_sup"]
        target_l = target.long()
        old_ce = F.cross_entropy(student_logits.detach(), target_l, ignore_index=self.ignore_index, reduction="none")
        for teacher_idx, (utility, pred, g_kd) in enumerate(zip(utils, teacher_preds, g_kds)):
            dot = (g_sup * g_kd).sum(dim=1)
            approx_improve = self.virtual_eta * dot
            virtual_logits = (student_logits.detach() - self.virtual_eta * g_kd).float()
            new_ce = F.cross_entropy(virtual_logits, target_l, ignore_index=self.ignore_index, reduction="none")
            ce_change = new_ce - old_ce
            for bin_idx, (lo, hi) in enumerate(UTILITY_BINS):
                mask = valid & (utility >= lo) & (utility < hi)
                count = mask.sum()
                if count <= 0:
                    continue
                dtype = self.utility_counts.dtype
                self.utility_counts[teacher_idx, bin_idx] += count.to(dtype)
                self.utility_correct[teacher_idx, bin_idx] += ((pred == target_l) & mask).sum().to(dtype)
                self.utility_approx_improve[teacher_idx, bin_idx] += approx_improve[mask].sum().to(dtype)
                self.utility_virtual_ce_change[teacher_idx, bin_idx] += ce_change[mask].sum().to(dtype)

    @torch.no_grad()
    def _add_confmat(self, buffer: torch.Tensor, preds: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        active = mask & (target != self.ignore_index)
        if active.sum() == 0:
            return
        true = target[active].long()
        pred = preds[active].long()
        keep = (true >= 0) & (true < self.num_classes) & (pred >= 0) & (pred < self.num_classes)
        if keep.sum() == 0:
            return
        idx = true[keep] * self.num_classes + pred[keep]
        counts = torch.bincount(idx, minlength=self.num_classes * self.num_classes).reshape(
            self.num_classes, self.num_classes
        )
        buffer += counts.to(device=buffer.device, dtype=buffer.dtype)

    @torch.no_grad()
    def _update_boundary_metrics(self, student_logits: torch.Tensor, target: torch.Tensor) -> None:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return
        pred = student_logits.detach().argmax(dim=1)
        gt_boundary = (build_boundary_soft_mask(target, self.ignore_index, radius=1, mode="distance") > 0.5) & valid
        pred_safe = pred.clone()
        pred_safe[~valid] = self.ignore_index
        pred_boundary = build_boundary_soft_mask(pred_safe, self.ignore_index, radius=1, mode="distance") > 0.5
        tp = (pred_boundary & gt_boundary).sum()
        fp = (pred_boundary & (~gt_boundary) & valid).sum()
        fn = ((~pred_boundary) & gt_boundary).sum()
        self.boundary_binary_counts[0] += tp.to(self.boundary_binary_counts.dtype)
        self.boundary_binary_counts[1] += fp.to(self.boundary_binary_counts.dtype)
        self.boundary_binary_counts[2] += fn.to(self.boundary_binary_counts.dtype)
        self._add_confmat(self.boundary_region_confmat, pred, target, gt_boundary)
        self._add_confmat(self.interior_region_confmat, pred, target, valid & (~gt_boundary))

    @staticmethod
    def _miou_from_confmat(confmat: torch.Tensor) -> Tuple[float, List[float]]:
        tp = torch.diag(confmat)
        fp = confmat.sum(dim=0) - tp
        fn = confmat.sum(dim=1) - tp
        denom = tp + fp + fn
        iou = torch.where(denom > 0, tp / denom, torch.zeros_like(tp))
        return float(iou.mean().item()), [float(v) for v in iou.tolist()]

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Mapping[str, Any],
        update_confusion: bool = False,
        epoch: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        if epoch is not None:
            self.set_epoch(int(epoch))
        size = tuple(int(v) for v in student_logits.shape[-2:])
        teacher_probs_t = self._teacher_probs(teacher_info, size=size, temperature=self.temperature)
        state = self._routing_state(student_logits, target, teacher_probs_t)
        ce = self._safe_ce(student_logits, target)
        csur = self._csur_loss(student_logits, target, state)
        pair_weights = self.confusion_state.pair_weight_matrix(
            gamma=self.confusion_gamma,
            max_pair_weight=self.max_pair_weight,
            use_dynamic=self._use_confusion_weighting(),
        )
        teacher_probs_b = self._teacher_probs(teacher_info, size=size, temperature=self.boundary_temperature)
        cbnt, cbnt_stats = self._cbnt_loss(student_logits, target, teacher_probs_b, state, pair_weights)
        lambda_csur_current = self._lambda_csur_current()
        lambda_cbnt_current = self._lambda_cbnt_current()
        total = self.lambda_ce * ce + lambda_csur_current * csur + lambda_cbnt_current * cbnt

        if update_confusion:
            self.confusion_state.update(student_logits.detach(), target.detach(), ignore_index=self.ignore_index)
            self._update_utility_bins(student_logits.detach(), target.detach(), state)
            self._update_boundary_metrics(student_logits.detach(), target.detach())
            for key, value in cbnt_stats.get("pair_counts", {}).items():
                self._pair_count_epoch[key] = self._pair_count_epoch.get(key, 0) + int(value)
            for key, value in cbnt_stats.get("pair_w1_sums", {}).items():
                self._pair_w1_epoch[key] = self._pair_w1_epoch.get(key, 0.0) + float(value)
            self._pair_skipped_epoch += int(cbnt_stats.get("skipped_count", 0))

        valid = state["valid"]
        h_l_active = state["utility_local"] > self.utility_threshold
        h_g_active = state["utility_global"] > self.utility_threshold
        active_kd = valid & (state["csur_gate"] > self.eps)
        both_pos = valid & h_l_active & h_g_active
        local_only = valid & h_l_active & (~h_g_active)
        global_only = valid & h_g_active & (~h_l_active)
        both_neg = valid & (~h_l_active) & (~h_g_active)
        q_sum = state["q_fused"].sum(dim=1)
        route_sum = state["route_local"] + state["route_global"]
        return {
            "total_loss": total,
            "loss_total": total.detach(),
            "loss_ce": ce.detach(),
            "loss_csur": csur.detach(),
            "loss_cbnt": cbnt.detach(),
            "lambda_csur_current": torch.tensor(lambda_csur_current, device=student_logits.device),
            "lambda_cbnt_current": torch.tensor(lambda_cbnt_current, device=student_logits.device),
            "local_mean_utility": masked_mean(state["utility_local"], valid).detach(),
            "global_mean_utility": masked_mean(state["utility_global"], valid).detach(),
            "local_positive_utility_ratio": masked_mean(h_l_active.float(), valid).detach(),
            "global_positive_utility_ratio": masked_mean(h_g_active.float(), valid).detach(),
            "both_positive_ratio": masked_mean(both_pos.float(), valid).detach(),
            "local_only_active_ratio": masked_mean(local_only.float(), valid).detach(),
            "global_only_active_ratio": masked_mean(global_only.float(), valid).detach(),
            "both_negative_ratio": masked_mean(both_neg.float(), valid).detach(),
            "mean_stability_penalty": masked_mean(0.5 * (state["stability_local"] + state["stability_global"]), valid, default=1.0).detach(),
            "mean_local_routing_weight": masked_mean(state["route_local"], valid, default=0.5).detach(),
            "mean_global_routing_weight": masked_mean(state["route_global"], valid, default=0.5).detach(),
            "mean_csur_gate": masked_mean(state["csur_gate"], valid, default=0.0).detach(),
            "active_kd_pixel_ratio": masked_mean(active_kd.float(), valid).detach(),
            "filtered_negative_utility_pixel_ratio": masked_mean(both_neg.float(), valid).detach(),
            "cbnt_valid_boundary_samples": torch.tensor(float(cbnt_stats.get("valid_count", 0)), device=student_logits.device),
            "cbnt_skipped_boundary_samples": torch.tensor(float(cbnt_stats.get("skipped_count", 0)), device=student_logits.device),
            "cbnt_mean_w1": torch.tensor(float(cbnt_stats.get("mean_w1", 0.0)), device=student_logits.device),
            "cbnt_weighted_mean_w1": torch.tensor(float(cbnt_stats.get("weighted_mean_w1", 0.0)), device=student_logits.device),
            "q_prob_sum_error": masked_mean((q_sum - 1.0).abs(), valid).detach(),
            "routing_sum_error": masked_mean((route_sum - 1.0).abs(), valid).detach(),
        }

    def _write_utility_csv(self, out: Path, epoch: int) -> None:
        path = out / f"v3_utility_calibration_epoch_{int(epoch):03d}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "teacher",
                    "utility_bin",
                    "pixel_count",
                    "teacher_prediction_accuracy",
                    "mean_approx_ce_improvement",
                    "mean_virtual_logit_ce_change",
                ]
            )
            for teacher_idx, teacher_name in enumerate(("local", "global")):
                for bin_idx, (lo, hi) in enumerate(UTILITY_BINS):
                    count = float(self.utility_counts[teacher_idx, bin_idx].detach().cpu().item())
                    denom = max(count, 1.0)
                    writer.writerow(
                        [
                            teacher_name,
                            f"[{lo},{hi})",
                            int(count),
                            f"{float(self.utility_correct[teacher_idx, bin_idx].cpu().item()) / denom:.8f}",
                            f"{float(self.utility_approx_improve[teacher_idx, bin_idx].cpu().item()) / denom:.8f}",
                            f"{float(self.utility_virtual_ce_change[teacher_idx, bin_idx].cpu().item()) / denom:.8f}",
                        ]
                    )

    def _write_boundary_pair_csv(self, out: Path, epoch: int, pair_weights: torch.Tensor) -> None:
        path = out / f"v3_boundary_pair_statistics_epoch_{int(epoch):03d}.csv"
        weights = pair_weights.detach().cpu()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_a", "class_b", "sample_count", "mean_w1", "dynamic_pair_weight"])
            for a in range(self.num_classes):
                for b in range(self.num_classes):
                    if a == b:
                        continue
                    key = f"{a}->{b}"
                    count = int(self._pair_count_epoch.get(key, 0))
                    mean_w1 = self._pair_w1_epoch.get(key, 0.0) / max(count, 1)
                    writer.writerow([self.class_names[a], self.class_names[b], count, f"{mean_w1:.8f}", f"{float(weights[a, b].item()):.8f}"])

    def _write_boundary_metrics_csv(self, out: Path, epoch: int) -> None:
        tp, fp, fn = [float(v) for v in self.boundary_binary_counts.detach().cpu().tolist()]
        boundary_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        boundary_iou = tp / max(tp + fp + fn, 1.0)
        b_miou, b_iou = self._miou_from_confmat(self.boundary_region_confmat.detach().cpu())
        i_miou, i_iou = self._miou_from_confmat(self.interior_region_confmat.detach().cpu())
        with open(out / f"v3_boundary_region_metrics_epoch_{int(epoch):03d}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerow(["boundary_f1", f"{boundary_f1:.8f}"])
            writer.writerow(["boundary_iou", f"{boundary_iou:.8f}"])
            writer.writerow(["boundary_trimap_iou", f"{b_miou:.8f}"])
            writer.writerow(["region_interior_miou", f"{i_miou:.8f}"])
            writer.writerow(["skipped_boundary_samples", int(self._pair_skipped_epoch)])
            for name, value in zip(self.class_names, b_iou):
                writer.writerow([f"boundary_iou_{name}", f"{value:.8f}"])
            for name, value in zip(self.class_names, i_iou):
                writer.writerow([f"interior_iou_{name}", f"{value:.8f}"])

    @torch.no_grad()
    def _reset_epoch_buffers(self) -> None:
        for name in (
            "utility_counts",
            "utility_correct",
            "utility_approx_improve",
            "utility_virtual_ce_change",
            "boundary_binary_counts",
            "boundary_region_confmat",
            "interior_region_confmat",
        ):
            getattr(self, name).zero_()
        self._pair_count_epoch = {}
        self._pair_w1_epoch = {}
        self._pair_skipped_epoch = 0

    @torch.no_grad()
    def on_epoch_end(self, epoch: int, output_dir: str | Path, class_names: Optional[Sequence[str]] = None) -> None:
        if class_names is not None:
            self.class_names = [str(v) for v in class_names]
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pair_weights = self.confusion_state.pair_weight_matrix(
            gamma=self.confusion_gamma,
            max_pair_weight=self.max_pair_weight,
            use_dynamic=self._use_confusion_weighting(),
        )
        self.confusion_state.save(out, epoch=epoch, class_names=self.class_names, pair_weights=pair_weights)
        self._write_utility_csv(out, epoch=epoch)
        self._write_boundary_pair_csv(out, epoch=epoch, pair_weights=pair_weights)
        self._write_boundary_metrics_csv(out, epoch=epoch)
        self._reset_epoch_buffers()
