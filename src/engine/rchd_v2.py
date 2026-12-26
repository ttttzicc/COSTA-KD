from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch import nn

from src.engine.rchd import jsd_map, normalized_entropy, stable_normalize_probs
from src.models import build_model
from src.utils.pathing import PROJECT_ROOT, resolve_project_path


TEACHER_LOGIT_KEYS = (
    "local_original",
    "local_hflip",
    "local_vflip",
    "global_original",
    "global_hflip",
    "global_vflip",
)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    resolved = resolve_project_path(path)
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, Mapping):
        if "out" in outputs:
            return outputs["out"]
        if "logits" in outputs:
            return outputs["logits"]
    return outputs


def relative_image_path(path: str | Path) -> str:
    resolved = resolve_project_path(path)
    try:
        return str(resolved.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(resolved)


def cache_key_for_image(path: str | Path) -> str:
    rel = relative_image_path(path)
    return hashlib.sha1(rel.encode("utf-8")).hexdigest()


def checkpoint_fingerprint(path: str | Path, hash_file: bool = False) -> str:
    resolved = resolve_project_path(path)
    if not resolved.exists():
        return str(resolved)
    if hash_file:
        h = hashlib.sha1()
        with open(resolved, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    stat = resolved.stat()
    payload = f"{resolved.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _temperature_from_payload(payload: Optional[Mapping[str, Any]], candidates: Sequence[str]) -> float:
    if not payload:
        return 1.0
    temps = payload.get("temperatures", payload)
    if not isinstance(temps, Mapping):
        return 1.0
    for key in candidates:
        if key not in temps:
            continue
        value = temps[key]
        if isinstance(value, Mapping):
            value = value.get("temperature", value.get("best_temperature", 1.0))
        return max(float(value), 1e-6)
    return 1.0


def load_v2_temperatures(path: str | Path | None) -> Tuple[float, float]:
    if path is None or str(path).strip() == "":
        return 1.0, 1.0
    resolved = resolve_project_path(path)
    if not resolved.exists():
        return 1.0, 1.0
    with open(resolved, "r", encoding="utf-8") as f:
        payload = json.load(f)
    local_t = _temperature_from_payload(
        payload,
        ("local_teacher", "cnn_teacher", "cnn", "teacher1", "teacher_1"),
    )
    global_t = _temperature_from_payload(
        payload,
        ("global_teacher", "transformer_teacher", "segformer", "teacher2", "teacher_2"),
    )
    return local_t, global_t


def resize_logits(
    logits: torch.Tensor,
    size: Tuple[int, int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    logits = logits.to(dtype=dtype)
    if tuple(logits.shape[-2:]) != tuple(size):
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return logits


def build_boundary_soft_mask(
    target: torch.Tensor,
    ignore_index: int,
    radius: int = 3,
    mode: str = "distance",
) -> torch.Tensor:
    target = target.long()
    valid = target != int(ignore_index)
    boundary = torch.zeros_like(valid, dtype=torch.bool)

    if target.shape[-1] > 1:
        diff_w = (target[..., :, 1:] != target[..., :, :-1]) & valid[..., :, 1:] & valid[..., :, :-1]
        boundary[..., :, 1:] |= diff_w
        boundary[..., :, :-1] |= diff_w
    if target.shape[-2] > 1:
        diff_h = (target[..., 1:, :] != target[..., :-1, :]) & valid[..., 1:, :] & valid[..., :-1, :]
        boundary[..., 1:, :] |= diff_h
        boundary[..., :-1, :] |= diff_h

    boundary = boundary & valid
    radius = max(0, int(radius))
    if radius == 0:
        return boundary.float()

    b = boundary.float().unsqueeze(1)
    valid_f = valid.float().unsqueeze(1)
    mode = str(mode or "distance").lower()

    if mode == "gaussian":
        coords = torch.arange(-radius, radius + 1, device=target.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        sigma = max(float(radius) / 2.0, 1.0)
        kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
        kernel = kernel / kernel.sum().clamp_min(1e-8)
        soft = F.conv2d(b, kernel.view(1, 1, *kernel.shape), padding=radius)
        soft = soft / soft.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return (soft * valid_f).squeeze(1).clamp(0.0, 1.0)

    soft = b.clone()
    previous = b > 0
    for dist_idx in range(1, radius + 1):
        dilated = F.max_pool2d(b, kernel_size=2 * dist_idx + 1, stride=1, padding=dist_idx) > 0
        ring = dilated & (~previous)
        weight = float(radius - dist_idx + 1) / float(radius + 1)
        soft = torch.where(ring, torch.full_like(soft, weight), soft)
        previous = dilated
    return (soft * valid_f).squeeze(1).clamp(0.0, 1.0)


def masked_mean(value: torch.Tensor, mask: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    weights = mask.float()
    denom = weights.sum()
    if denom <= 0:
        return value.sum() * 0.0 + float(default)
    return (value.float() * weights).sum() / denom.clamp_min(1.0)


def minmax_normalize_map(value: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    b = value.shape[0]
    flat = value.float().reshape(b, -1)
    valid = valid_mask.reshape(b, -1).bool()
    out = torch.zeros_like(flat)
    for idx in range(b):
        vals = flat[idx][valid[idx]]
        if vals.numel() == 0:
            continue
        lo = vals.min()
        hi = vals.max()
        if float((hi - lo).detach().abs().item()) < eps:
            out[idx][valid[idx]] = vals.clamp(0.0, 1.0)
        else:
            out[idx][valid[idx]] = ((vals - lo) / (hi - lo).clamp_min(eps)).clamp(0.0, 1.0)
    return out.reshape_as(value)


class RCHDTeacherProviderV2:
    """Frozen local/global teachers with online inference or validated logit cache."""

    def __init__(
        self,
        local_config: str,
        local_ckpt: str,
        global_config: str,
        global_ckpt: str,
        num_classes: int,
        device: torch.device,
        class_names: Sequence[str],
        temperature_path: str = "",
        use_calibration: bool = True,
        local_temperature: Optional[float] = None,
        global_temperature: Optional[float] = None,
        online_teacher_forward: bool = True,
        cache_dir: str = "",
        cache_resolution: Sequence[int] = (256, 256),
        validate_cache: bool = True,
        cache_strict_checkpoint: bool = True,
        hash_checkpoints: bool = False,
    ):
        self.device = device
        self.num_classes = int(num_classes)
        self.class_names = [str(v) for v in class_names]
        self.online_teacher_forward = bool(online_teacher_forward)
        self.cache_dir = resolve_project_path(cache_dir) if cache_dir else None
        self.cache_resolution = tuple(int(v) for v in cache_resolution)
        self.validate_cache = bool(validate_cache)
        self.cache_strict_checkpoint = bool(cache_strict_checkpoint)
        self.local_config = str(local_config)
        self.global_config = str(global_config)
        self.local_ckpt = str(resolve_project_path(local_ckpt))
        self.global_ckpt = str(resolve_project_path(global_ckpt))
        self.teacher_paths = {"local": self.local_ckpt, "global": self.global_ckpt}
        self.teacher_fingerprints = {
            "local": checkpoint_fingerprint(local_ckpt, hash_file=hash_checkpoints),
            "global": checkpoint_fingerprint(global_ckpt, hash_file=hash_checkpoints),
        }

        calib_local_t, calib_global_t = load_v2_temperatures(temperature_path) if use_calibration else (1.0, 1.0)
        self.local_temperature = float(local_temperature) if local_temperature is not None else calib_local_t
        self.global_temperature = float(global_temperature) if global_temperature is not None else calib_global_t

        self.local_teacher: Optional[nn.Module] = None
        self.global_teacher: Optional[nn.Module] = None
        if self.online_teacher_forward:
            self.local_teacher = self._load_teacher(self.local_config, self.local_ckpt, "local_teacher")
            self.global_teacher = self._load_teacher(self.global_config, self.global_ckpt, "global_teacher")
        elif self.cache_dir is None:
            raise ValueError("cache_dir is required when online_teacher_forward=false")

    def _load_teacher(self, config_path: str, ckpt_path: str, teacher_name: str) -> nn.Module:
        cfg = load_yaml(config_path)
        ckpt = resolve_project_path(ckpt_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"{teacher_name} checkpoint not found: {ckpt}")
        model_cfg = dict(cfg["model"], pretrained_backbone=False, pretrained_checkpoint="")
        model = build_model(model_cfg, num_classes=self.num_classes).to(self.device)
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        model.load_state_dict(state, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    @staticmethod
    def _forward_views(model: nn.Module, images: torch.Tensor, prefix: str) -> Dict[str, torch.Tensor]:
        original = extract_logits(model(images))
        hflip = torch.flip(extract_logits(model(torch.flip(images, dims=(-1,)))), dims=(-1,))
        vflip = torch.flip(extract_logits(model(torch.flip(images, dims=(-2,)))), dims=(-2,))
        return {
            f"{prefix}_original": original,
            f"{prefix}_hflip": hflip,
            f"{prefix}_vflip": vflip,
        }

    @torch.no_grad()
    def _infer_online(self, images: torch.Tensor, target_size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        if self.local_teacher is None or self.global_teacher is None:
            raise RuntimeError("online teachers are not loaded")
        self.local_teacher.eval()
        self.global_teacher.eval()
        logits = {}
        logits.update(self._forward_views(self.local_teacher, images, "local"))
        logits.update(self._forward_views(self.global_teacher, images, "global"))
        logits = {key: resize_logits(value, target_size) for key, value in logits.items()}
        logits["local_temperature"] = torch.tensor(self.local_temperature, device=images.device)
        logits["global_temperature"] = torch.tensor(self.global_temperature, device=images.device)
        return logits

    def _validate_cache_payload(self, payload: Mapping[str, Any], image_path: str | Path) -> None:
        if not self.validate_cache:
            return
        metadata = payload.get("metadata", {})
        expected_rel = relative_image_path(image_path)
        got_rel = metadata.get("image_relative_path")
        if got_rel != expected_rel:
            raise ValueError(f"teacher cache image mismatch: expected={expected_rel}, got={got_rel}")
        got_classes = [str(v) for v in metadata.get("class_order", [])]
        if got_classes != self.class_names:
            raise ValueError(f"teacher cache class_order mismatch for {expected_rel}: {got_classes} vs {self.class_names}")
        got_num_classes = int(metadata.get("num_classes", -1))
        if got_num_classes != self.num_classes:
            raise ValueError(f"teacher cache num_classes mismatch for {expected_rel}: {got_num_classes} vs {self.num_classes}")
        if not self.cache_strict_checkpoint:
            return
        teacher_paths = metadata.get("teacher_checkpoints", {})
        if teacher_paths:
            for name in ("local", "global"):
                if str(teacher_paths.get(name, "")) != self.teacher_paths[name]:
                    raise ValueError(
                        f"teacher cache checkpoint path mismatch for {expected_rel} {name}: "
                        f"{teacher_paths.get(name)} vs {self.teacher_paths[name]}"
                    )
        teacher_hashes = metadata.get("teacher_checkpoint_hashes", {})
        if teacher_hashes:
            for name in ("local", "global"):
                if str(teacher_hashes.get(name, "")) != self.teacher_fingerprints[name]:
                    raise ValueError(
                        f"teacher cache checkpoint fingerprint mismatch for {expected_rel} {name}: "
                        f"{teacher_hashes.get(name)} vs {self.teacher_fingerprints[name]}"
                    )

    def _infer_from_cache(
        self,
        image_paths: Sequence[str | Path],
        target_size: Tuple[int, int],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        if self.cache_dir is None:
            raise RuntimeError("cache_dir is not configured")
        per_key: Dict[str, List[torch.Tensor]] = {key: [] for key in TEACHER_LOGIT_KEYS}
        for image_path in image_paths:
            cache_path = self.cache_dir / f"{cache_key_for_image(image_path)}.pt"
            if not cache_path.exists():
                raise FileNotFoundError(f"teacher cache missing for {image_path}: {cache_path}")
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            self._validate_cache_payload(payload, image_path)
            logits = payload.get("logits", payload)
            for key in TEACHER_LOGIT_KEYS:
                if key not in logits:
                    raise KeyError(f"teacher cache {cache_path} missing logits key: {key}")
                tensor = logits[key].float()
                if int(tensor.shape[0]) != self.num_classes:
                    raise ValueError(f"teacher cache {cache_path} {key} class dim mismatch: {tuple(tensor.shape)}")
                per_key[key].append(tensor)
        stacked = {
            key: resize_logits(torch.stack(values, dim=0).to(device), target_size)
            for key, values in per_key.items()
        }
        stacked["local_temperature"] = torch.tensor(self.local_temperature, device=device)
        stacked["global_temperature"] = torch.tensor(self.global_temperature, device=device)
        return stacked

    @torch.no_grad()
    def infer(
        self,
        images: torch.Tensor,
        image_paths: Optional[Sequence[str | Path]] = None,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        size = tuple(int(v) for v in (target_size or images.shape[-2:]))
        if self.online_teacher_forward:
            return self._infer_online(images, size)
        if image_paths is None:
            raise ValueError("image_paths are required when using teacher logits cache")
        return self._infer_from_cache(image_paths=image_paths, target_size=size, device=images.device)

    def assert_teachers_frozen(self) -> None:
        for name, model in (("local", self.local_teacher), ("global", self.global_teacher)):
            if model is None:
                continue
            bad = [p for p in model.parameters() if p.requires_grad]
            if bad:
                raise RuntimeError(f"{name} teacher has trainable parameters")


class DynamicStudentConfusionGraph(nn.Module):
    def __init__(self, num_classes: int, rho: float = 0.9):
        super().__init__()
        self.num_classes = int(num_classes)
        self.rho = float(rho)
        self.register_buffer("graph", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float32))

    @torch.no_grad()
    def update(self, student_logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> None:
        preds = torch.argmax(student_logits.detach(), dim=1).long()
        valid = target != int(ignore_index)
        if valid.sum() == 0:
            return
        true = target[valid].view(-1).long()
        pred = preds[valid].view(-1).long()
        keep = (true >= 0) & (true < self.num_classes) & (pred >= 0) & (pred < self.num_classes)
        if keep.sum() == 0:
            return
        indices = true[keep] * self.num_classes + pred[keep]
        counts = torch.bincount(indices, minlength=self.num_classes * self.num_classes).reshape(
            self.num_classes, self.num_classes
        ).to(self.graph.device, dtype=self.graph.dtype)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        row_sum = counts.sum(dim=1, keepdim=True)
        current = torch.where(row_sum > 0, counts / row_sum.clamp_min(1.0), torch.zeros_like(counts))
        current.fill_diagonal_(0.0)
        active_rows = (row_sum.squeeze(1) > 0).float().view(-1, 1)
        updated = self.rho * self.graph + (1.0 - self.rho) * current
        self.graph.copy_(torch.where(active_rows > 0, updated, self.graph))
        self.graph.fill_diagonal_(0.0)
        self.graph.clamp_(min=0.0)

    @torch.no_grad()
    def b_star(self, edge_min: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mat = self.graph.detach()
        weights, indices = torch.max(mat, dim=1)
        valid = weights > float(edge_min)
        indices = torch.where(valid, indices, torch.full_like(indices, -1))
        return indices.long(), weights.float(), valid

    @torch.no_grad()
    def save(self, output_dir: str | Path, epoch: int, class_names: Sequence[str]) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mat = self.graph.detach().float().cpu().numpy()
        np.save(out / f"confusion_graph_epoch_{int(epoch):03d}.npy", mat)

        b_idx, b_weight, _ = self.b_star()
        b_idx_cpu = b_idx.detach().cpu().tolist()
        b_weight_cpu = b_weight.detach().cpu().tolist()
        csv_path = out / f"confusion_graph_epoch_{int(epoch):03d}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_name", *class_names, "b_star", "edge_weight"])
            for row_idx, row in enumerate(mat.tolist()):
                b = int(b_idx_cpu[row_idx])
                b_name = class_names[b] if 0 <= b < len(class_names) else ""
                writer.writerow([class_names[row_idx], *[f"{v:.8f}" for v in row], b_name, f"{b_weight_cpu[row_idx]:.8f}"])

        try:
            import cv2

            scaled = mat.copy()
            max_val = float(scaled.max())
            if max_val > 0:
                scaled = scaled / max_val
            heat = (scaled * 255.0).clip(0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(heat, cv2.COLORMAP_VIRIDIS)
            cv2.imwrite(str(out / "confusion_graph_latest.png"), heat)
        except Exception:
            pass


class RCHDLossV2(nn.Module):
    requires_rchd_v2_teacher = True
    deployment_student_only = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        class_names: Optional[Sequence[str]] = None,
        lambda_ce: float = 1.0,
        lambda_resp: float = 0.3,
        lambda_cgmd: float = 0.1,
        temperature: float = 2.0,
        alpha: float = 0.5,
        beta_u: float = 1.0,
        beta_e: float = 2.0,
        beta_d: float = 2.0,
        rho: float = 0.9,
        gate_min: float = 0.05,
        resp_warmup_epochs: int = 5,
        confusion_warmup_epochs: int = 10,
        cgmd_warmup_epochs: int = 5,
        boundary_radius: int = 3,
        boundary_mode: str = "distance",
        enable_reliability: bool = True,
        enable_equivariance: bool = True,
        equivariance_mode: str = "random",
        enable_structure_prior: bool = True,
        enable_disagreement_gate: bool = True,
        enable_cgmd: bool = True,
        use_dynamic_confusion: bool = True,
        fixed_confusion_pairs: Optional[Any] = None,
        edge_min: float = 1e-6,
        class_weights: Optional[Sequence[float]] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = [str(v) for v in (class_names or [str(i) for i in range(self.num_classes)])]
        self.lambda_ce = float(lambda_ce)
        self.lambda_resp = float(lambda_resp)
        self.lambda_cgmd = float(lambda_cgmd)
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.beta_u = float(beta_u)
        self.beta_e = float(beta_e)
        self.beta_d = float(beta_d)
        self.gate_min = float(gate_min)
        self.resp_warmup_epochs = int(resp_warmup_epochs)
        self.confusion_warmup_epochs = int(confusion_warmup_epochs)
        self.cgmd_warmup_epochs = int(cgmd_warmup_epochs)
        self.boundary_radius = int(boundary_radius)
        self.boundary_mode = str(boundary_mode)
        self.enable_reliability = bool(enable_reliability)
        self.enable_equivariance = bool(enable_equivariance)
        self.equivariance_mode = str(equivariance_mode).lower()
        self.enable_structure_prior = bool(enable_structure_prior)
        self.enable_disagreement_gate = bool(enable_disagreement_gate)
        self.enable_cgmd = bool(enable_cgmd)
        self.use_dynamic_confusion = bool(use_dynamic_confusion)
        self.edge_min = float(edge_min)
        self.eps = float(eps)
        self.current_epoch = 0
        self.confusion_state = DynamicStudentConfusionGraph(num_classes=self.num_classes, rho=float(rho))

        if class_weights is not None:
            if len(class_weights) != self.num_classes:
                raise ValueError("class_weights length must equal num_classes")
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

        pair_map, pair_weights = self._parse_fixed_pairs(fixed_confusion_pairs)
        self.register_buffer("fixed_pair_map", pair_map)
        self.register_buffer("fixed_pair_weights", pair_weights)
        self._register_statistics_buffers()

    def _register_statistics_buffers(self) -> None:
        self.register_buffer("reliability_counts", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("reliability_local_correct", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("reliability_global_correct", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("reliability_fused_correct", torch.zeros(5, dtype=torch.float64))
        self.register_buffer("disagreement_counts", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("disagreement_local_correct", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("disagreement_global_correct", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("disagreement_fused_correct", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("disagreement_student_correct", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("boundary_binary_counts", torch.zeros(3, dtype=torch.float64))
        self.register_buffer("boundary_region_confmat", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float64))
        self.register_buffer("interior_region_confmat", torch.zeros(self.num_classes, self.num_classes, dtype=torch.float64))

    def _parse_fixed_pairs(self, pairs: Optional[Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        pair_map = torch.full((self.num_classes,), -1, dtype=torch.long)
        pair_weights = torch.zeros((self.num_classes,), dtype=torch.float32)
        if pairs is None:
            return pair_map, pair_weights
        if isinstance(pairs, Mapping):
            iterable: Iterable[Any] = pairs.items()
        else:
            iterable = pairs
        if isinstance(pairs, Sequence) and not isinstance(pairs, (str, bytes)) and len(pairs) == self.num_classes:
            if all(not isinstance(item, (list, tuple, dict)) for item in pairs):
                iterable = enumerate(pairs)
        for item in iterable:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Mapping):
                a = int(item[0])
                value = item[1]
                b = int(value.get("target", value.get("b", -1)))
                weight = float(value.get("weight", 1.0))
            elif isinstance(item, tuple) and len(item) == 2 and not isinstance(item[1], (list, tuple, dict)):
                a, b = int(item[0]), int(item[1])
                weight = 1.0
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                a, b = int(item[0]), int(item[1])
                weight = float(item[2]) if len(item) >= 3 else 1.0
            else:
                continue
            if 0 <= a < self.num_classes and 0 <= b < self.num_classes and a != b:
                pair_map[a] = b
                pair_weights[a] = max(float(weight), 0.0)
        return pair_map, pair_weights

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _scheduled_lambda_resp(self) -> float:
        if self.lambda_resp <= 0:
            return 0.0
        if self.resp_warmup_epochs <= 0:
            return self.lambda_resp
        progress = min(max(float(self.current_epoch - 1), 0.0) / float(self.resp_warmup_epochs), 1.0)
        return self.lambda_resp * progress

    def _scheduled_lambda_cgmd(self) -> float:
        if self.lambda_cgmd <= 0 or not self.enable_cgmd:
            return 0.0
        if self.current_epoch <= self.confusion_warmup_epochs:
            return 0.0
        if self.cgmd_warmup_epochs <= 0:
            return self.lambda_cgmd
        progress = min(
            max(float(self.current_epoch - self.confusion_warmup_epochs), 0.0) / float(self.cgmd_warmup_epochs),
            1.0,
        )
        return self.lambda_cgmd * progress

    def _safe_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return F.cross_entropy(logits, target.long(), weight=weight, ignore_index=self.ignore_index)

    def _get_logit(self, teacher_info: Mapping[str, Any], key: str, target_size: Tuple[int, int]) -> torch.Tensor:
        source = teacher_info.get("logits", teacher_info)
        if key not in source:
            raise KeyError(f"RCHD v2 teacher_info missing key: {key}")
        return resize_logits(source[key], target_size)

    def _teacher_temperature(self, teacher_info: Mapping[str, Any], key: str, device: torch.device) -> float:
        value = teacher_info.get(key, 1.0)
        if isinstance(value, torch.Tensor):
            return max(float(value.detach().float().mean().item()), 1e-6)
        return max(float(value), 1e-6)

    def _select_equivariance_prob(self, p_h: torch.Tensor, p_v: torch.Tensor) -> torch.Tensor:
        if self.equivariance_mode == "average":
            return stable_normalize_probs(0.5 * (p_h + p_v), eps=self.eps)
        if self.equivariance_mode == "hflip":
            return p_h
        if self.equivariance_mode == "vflip":
            return p_v
        return p_h if random.random() < 0.5 else p_v

    def _build_teacher_target(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Mapping[str, Any],
    ) -> Dict[str, torch.Tensor]:
        target_size = tuple(int(v) for v in student_logits.shape[-2:])
        local_t = self._teacher_temperature(teacher_info, "local_temperature", student_logits.device)
        global_t = self._teacher_temperature(teacher_info, "global_temperature", student_logits.device)

        local_original = torch.softmax(self._get_logit(teacher_info, "local_original", target_size) / local_t, dim=1)
        local_hflip = torch.softmax(self._get_logit(teacher_info, "local_hflip", target_size) / local_t, dim=1)
        local_vflip = torch.softmax(self._get_logit(teacher_info, "local_vflip", target_size) / local_t, dim=1)
        global_original = torch.softmax(self._get_logit(teacher_info, "global_original", target_size) / global_t, dim=1)
        global_hflip = torch.softmax(self._get_logit(teacher_info, "global_hflip", target_size) / global_t, dim=1)
        global_vflip = torch.softmax(self._get_logit(teacher_info, "global_vflip", target_size) / global_t, dim=1)

        p_local = stable_normalize_probs(local_original, eps=self.eps)
        p_global = stable_normalize_probs(global_original, eps=self.eps)
        valid = target != self.ignore_index
        boundary = build_boundary_soft_mask(
            target=target,
            ignore_index=self.ignore_index,
            radius=self.boundary_radius,
            mode=self.boundary_mode,
        ).to(student_logits.device)

        if self.enable_equivariance:
            local_trans = self._select_equivariance_prob(local_hflip, local_vflip)
            global_trans = self._select_equivariance_prob(global_hflip, global_vflip)
            e_local = jsd_map(p_local, local_trans, eps=self.eps)
            e_global = jsd_map(p_global, global_trans, eps=self.eps)
        else:
            e_local = torch.zeros_like(target, dtype=student_logits.dtype, device=student_logits.device)
            e_global = torch.zeros_like(e_local)

        u_local = normalized_entropy(p_local, eps=self.eps)
        u_global = normalized_entropy(p_global, eps=self.eps)

        if self.enable_structure_prior:
            s_local = 1.0 + self.alpha * boundary
            s_global = 1.0 + self.alpha * (1.0 - boundary)
        else:
            s_local = torch.ones_like(boundary)
            s_global = torch.ones_like(boundary)

        if self.enable_reliability:
            r_local = s_local * torch.exp(-self.beta_u * u_local - self.beta_e * e_local)
            r_global = s_global * torch.exp(-self.beta_u * u_global - self.beta_e * e_global)
        else:
            r_local = torch.ones_like(boundary)
            r_global = torch.ones_like(boundary)

        denom = (r_local + r_global).clamp_min(self.eps)
        w_local = (r_local / denom).detach()
        w_global = (r_global / denom).detach()
        q = stable_normalize_probs(w_local.unsqueeze(1) * p_local + w_global.unsqueeze(1) * p_global, eps=self.eps).detach()

        disagreement = jsd_map(p_local, p_global, eps=self.eps).detach()
        r_local_norm = minmax_normalize_map(r_local.detach(), valid, eps=self.eps)
        r_global_norm = minmax_normalize_map(r_global.detach(), valid, eps=self.eps)
        r_max_norm = torch.maximum(r_local_norm, r_global_norm)
        if self.enable_disagreement_gate:
            delta_w = (w_local - w_global).abs().detach()
            gate = r_max_norm * torch.exp(-self.beta_d * disagreement * (1.0 - delta_w))
            gate = gate.clamp(self.gate_min, 1.0).detach()
        else:
            gate = torch.ones_like(disagreement)

        return {
            "p_local": p_local.detach(),
            "p_global": p_global.detach(),
            "q": q,
            "gate": gate,
            "w_local": w_local,
            "w_global": w_global,
            "u_local": u_local.detach(),
            "u_global": u_global.detach(),
            "e_local": e_local.detach(),
            "e_global": e_global.detach(),
            "r_local": r_local.detach(),
            "r_global": r_global.detach(),
            "r_max_norm": r_max_norm.detach(),
            "disagreement": disagreement,
            "boundary": boundary.detach(),
            "valid": valid,
        }

    def _response_kd(self, student_logits: torch.Tensor, target: torch.Tensor, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        valid = (target != self.ignore_index).float()
        weights = valid * gate.float()
        if weights.sum() <= 0:
            return student_logits.sum() * 0.0
        t = max(float(self.temperature), self.eps)
        student_logp = F.log_softmax(student_logits / t, dim=1)
        kl_map = F.kl_div(student_logp, q, reduction="none").sum(dim=1)
        return (kl_map * weights).sum() / weights.sum().clamp_min(self.eps) * (t * t)

    def _dynamic_pairs(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_dynamic_confusion:
            pair_map, pair_weights, _ = self.confusion_state.b_star(edge_min=self.edge_min)
            return pair_map.to(device), pair_weights.to(device)
        return self.fixed_pair_map.to(device), self.fixed_pair_weights.to(device)

    def _cgmd_loss(self, student_logits: torch.Tensor, target: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pair_map, pair_weights = self._dynamic_pairs(student_logits.device)
        if pair_weights.sum() <= 0:
            return student_logits.sum() * 0.0, pair_weights.mean()
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return student_logits.sum() * 0.0, pair_weights.mean()

        target_safe = target.clone()
        target_safe[~valid] = 0
        b_map = pair_map[target_safe].long()
        edge_map = pair_weights[target_safe].float()
        active = valid & (b_map >= 0) & (edge_map > self.edge_min)
        if active.sum() == 0:
            return student_logits.sum() * 0.0, edge_map[valid].mean() if valid.sum() > 0 else pair_weights.mean()

        a_idx = target_safe.unsqueeze(1)
        b_idx = b_map.clamp_min(0).unsqueeze(1)
        s_a = student_logits.gather(1, a_idx).squeeze(1)
        s_b = student_logits.gather(1, b_idx).squeeze(1)
        m_s = s_a - s_b

        log_q = torch.log(q.clamp_min(self.eps))
        q_a = log_q.gather(1, a_idx).squeeze(1)
        q_b = log_q.gather(1, b_idx).squeeze(1)
        m_q = (q_a - q_b).detach()

        per_pixel = F.smooth_l1_loss(m_s, m_q, reduction="none")
        weights = edge_map * active.float()
        return (per_pixel * weights).sum() / weights.sum().clamp_min(self.eps), weights[active].mean()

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
    def _update_epoch_statistics(self, student_logits: torch.Tensor, target: torch.Tensor, state: Mapping[str, torch.Tensor]) -> None:
        valid = state["valid"].bool()
        if valid.sum() == 0:
            return
        local_pred = state["p_local"].argmax(dim=1)
        global_pred = state["p_global"].argmax(dim=1)
        fused_pred = state["q"].argmax(dim=1)
        student_pred = student_logits.detach().argmax(dim=1)
        target_l = target.long()

        reliability = state["r_max_norm"].clamp(0.0, 1.0)
        bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0000001)]
        for idx, (lo, hi) in enumerate(bins):
            mask = valid & (reliability >= lo) & (reliability < hi)
            count = mask.sum()
            if count <= 0:
                continue
            self.reliability_counts[idx] += count.to(self.reliability_counts.dtype)
            self.reliability_local_correct[idx] += ((local_pred == target_l) & mask).sum().to(self.reliability_counts.dtype)
            self.reliability_global_correct[idx] += ((global_pred == target_l) & mask).sum().to(self.reliability_counts.dtype)
            self.reliability_fused_correct[idx] += ((fused_pred == target_l) & mask).sum().to(self.reliability_counts.dtype)

        disagreement = state["disagreement"].clamp(0.0, 1.0)
        d_bins = [(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0000001)]
        for idx, (lo, hi) in enumerate(d_bins):
            mask = valid & (disagreement >= lo) & (disagreement < hi)
            count = mask.sum()
            if count <= 0:
                continue
            self.disagreement_counts[idx] += count.to(self.disagreement_counts.dtype)
            self.disagreement_local_correct[idx] += ((local_pred == target_l) & mask).sum().to(self.disagreement_counts.dtype)
            self.disagreement_global_correct[idx] += ((global_pred == target_l) & mask).sum().to(self.disagreement_counts.dtype)
            self.disagreement_fused_correct[idx] += ((fused_pred == target_l) & mask).sum().to(self.disagreement_counts.dtype)
            self.disagreement_student_correct[idx] += ((student_pred == target_l) & mask).sum().to(self.disagreement_counts.dtype)

        gt_boundary = (state["boundary"] > 0.5) & valid
        pred_target = student_pred.clone()
        pred_target[~valid] = self.ignore_index
        pred_boundary = build_boundary_soft_mask(pred_target, self.ignore_index, radius=1, mode="distance") > 0.5
        tp = (pred_boundary & gt_boundary).sum()
        fp = (pred_boundary & (~gt_boundary) & valid).sum()
        fn = ((~pred_boundary) & gt_boundary).sum()
        self.boundary_binary_counts[0] += tp.to(self.boundary_binary_counts.dtype)
        self.boundary_binary_counts[1] += fp.to(self.boundary_binary_counts.dtype)
        self.boundary_binary_counts[2] += fn.to(self.boundary_binary_counts.dtype)
        self._add_confmat(self.boundary_region_confmat, student_pred, target_l, gt_boundary)
        self._add_confmat(self.interior_region_confmat, student_pred, target_l, valid & (~gt_boundary))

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

        state = self._build_teacher_target(student_logits=student_logits, target=target, teacher_info=teacher_info)
        ce = self._safe_ce(student_logits, target)
        resp = self._response_kd(student_logits, target, state["q"], state["gate"])
        cgmd, mean_edge = self._cgmd_loss(student_logits, target, state["q"])
        lambda_resp_current = self._scheduled_lambda_resp()
        lambda_cgmd_current = self._scheduled_lambda_cgmd()
        total = self.lambda_ce * ce + lambda_resp_current * resp + lambda_cgmd_current * cgmd

        if update_confusion:
            self.confusion_state.update(student_logits.detach(), target.detach(), ignore_index=self.ignore_index)
            self._update_epoch_statistics(student_logits.detach(), target.detach(), state)

        valid = state["valid"]
        boundary_mask = valid & (state["boundary"] > 0.5)
        interior_mask = valid & (state["boundary"] <= 0.1)
        w_sum = state["w_local"] + state["w_global"]
        q_sum = state["q"].sum(dim=1)
        return {
            "total_loss": total,
            "loss_total": total.detach(),
            "loss_ce": ce.detach(),
            "loss_resp": resp.detach(),
            "loss_cgmd": cgmd.detach(),
            "lambda_resp_current": torch.tensor(lambda_resp_current, device=student_logits.device),
            "lambda_cgmd_current": torch.tensor(lambda_cgmd_current, device=student_logits.device),
            "local_mean_entropy": masked_mean(state["u_local"], valid).detach(),
            "global_mean_entropy": masked_mean(state["u_global"], valid).detach(),
            "local_mean_equivariance": masked_mean(state["e_local"], valid).detach(),
            "global_mean_equivariance": masked_mean(state["e_global"], valid).detach(),
            "local_mean_reliability": masked_mean(state["r_local"], valid).detach(),
            "global_mean_reliability": masked_mean(state["r_global"], valid).detach(),
            "mean_teacher_disagreement": masked_mean(state["disagreement"], valid).detach(),
            "mean_disagreement_gate": masked_mean(state["gate"], valid, default=1.0).detach(),
            "mean_local_weight": masked_mean(state["w_local"], valid, default=0.5).detach(),
            "mean_global_weight": masked_mean(state["w_global"], valid, default=0.5).detach(),
            "boundary_local_weight": masked_mean(state["w_local"], boundary_mask, default=0.5).detach(),
            "boundary_global_weight": masked_mean(state["w_global"], boundary_mask, default=0.5).detach(),
            "interior_local_weight": masked_mean(state["w_local"], interior_mask, default=0.5).detach(),
            "interior_global_weight": masked_mean(state["w_global"], interior_mask, default=0.5).detach(),
            "dynamic_confusion_edge_mean": mean_edge.detach(),
            "q_prob_sum_error": masked_mean((q_sum - 1.0).abs(), valid).detach(),
            "w_sum_error": masked_mean((w_sum - 1.0).abs(), valid).detach(),
            "gate_min_seen": state["gate"][valid].min().detach() if valid.sum() > 0 else torch.tensor(1.0, device=student_logits.device),
            "gate_max_seen": state["gate"][valid].max().detach() if valid.sum() > 0 else torch.tensor(1.0, device=student_logits.device),
        }

    @staticmethod
    def _miou_from_confmat(confmat: torch.Tensor) -> Tuple[float, List[float]]:
        tp = torch.diag(confmat)
        fp = confmat.sum(dim=0) - tp
        fn = confmat.sum(dim=1) - tp
        denom = tp + fp + fn
        iou = torch.where(denom > 0, tp / denom, torch.zeros_like(tp))
        return float(iou.mean().item()), [float(v) for v in iou.tolist()]

    def _write_reliability_csv(self, output_dir: Path, epoch: int) -> None:
        path = output_dir / f"reliability_calibration_epoch_{int(epoch):03d}.csv"
        bins = ["[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
        counts = self.reliability_counts.detach().cpu()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["reliability_bin", "pixel_count", "local_teacher_acc", "global_teacher_acc", "fused_target_acc"])
            for idx, name in enumerate(bins):
                count = float(counts[idx].item())
                denom = max(count, 1.0)
                writer.writerow(
                    [
                        name,
                        int(count),
                        f"{float(self.reliability_local_correct[idx].cpu().item()) / denom:.8f}",
                        f"{float(self.reliability_global_correct[idx].cpu().item()) / denom:.8f}",
                        f"{float(self.reliability_fused_correct[idx].cpu().item()) / denom:.8f}",
                    ]
                )

    def _write_disagreement_csv(self, output_dir: Path, epoch: int) -> None:
        path = output_dir / f"disagreement_analysis_epoch_{int(epoch):03d}.csv"
        bins = ["low", "medium", "high"]
        counts = self.disagreement_counts.detach().cpu()
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "disagreement_bin",
                    "pixel_count",
                    "local_teacher_acc",
                    "global_teacher_acc",
                    "fused_target_acc",
                    "student_acc",
                ]
            )
            for idx, name in enumerate(bins):
                count = float(counts[idx].item())
                denom = max(count, 1.0)
                writer.writerow(
                    [
                        name,
                        int(count),
                        f"{float(self.disagreement_local_correct[idx].cpu().item()) / denom:.8f}",
                        f"{float(self.disagreement_global_correct[idx].cpu().item()) / denom:.8f}",
                        f"{float(self.disagreement_fused_correct[idx].cpu().item()) / denom:.8f}",
                        f"{float(self.disagreement_student_correct[idx].cpu().item()) / denom:.8f}",
                    ]
                )

    def _write_boundary_csv(self, output_dir: Path, epoch: int) -> None:
        tp, fp, fn = [float(v) for v in self.boundary_binary_counts.detach().cpu().tolist()]
        boundary_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        boundary_iou = tp / max(tp + fp + fn, 1.0)
        b_miou, b_iou = self._miou_from_confmat(self.boundary_region_confmat.detach().cpu())
        i_miou, i_iou = self._miou_from_confmat(self.interior_region_confmat.detach().cpu())
        path = output_dir / f"boundary_region_metrics_epoch_{int(epoch):03d}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            writer.writerow(["boundary_f1", f"{boundary_f1:.8f}"])
            writer.writerow(["boundary_iou", f"{boundary_iou:.8f}"])
            writer.writerow(["boundary_region_miou", f"{b_miou:.8f}"])
            writer.writerow(["interior_region_miou", f"{i_miou:.8f}"])
            for name, value in zip(self.class_names, b_iou):
                writer.writerow([f"boundary_iou_{name}", f"{value:.8f}"])
            for name, value in zip(self.class_names, i_iou):
                writer.writerow([f"interior_iou_{name}", f"{value:.8f}"])

    @torch.no_grad()
    def _reset_epoch_statistics(self) -> None:
        for name in (
            "reliability_counts",
            "reliability_local_correct",
            "reliability_global_correct",
            "reliability_fused_correct",
            "disagreement_counts",
            "disagreement_local_correct",
            "disagreement_global_correct",
            "disagreement_fused_correct",
            "disagreement_student_correct",
            "boundary_binary_counts",
            "boundary_region_confmat",
            "interior_region_confmat",
        ):
            getattr(self, name).zero_()

    @torch.no_grad()
    def on_epoch_end(self, epoch: int, output_dir: str | Path, class_names: Optional[Sequence[str]] = None) -> None:
        names = [str(v) for v in (class_names or self.class_names)]
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.confusion_state.save(out, epoch=epoch, class_names=names)
        self._write_reliability_csv(out, epoch=epoch)
        self._write_disagreement_csv(out, epoch=epoch)
        self._write_boundary_csv(out, epoch=epoch)
        self._reset_epoch_statistics()
