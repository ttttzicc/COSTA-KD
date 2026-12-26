from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
import yaml

from src.models import build_model
from src.utils.pathing import resolve_project_path


TEACHER_KEYS = ("cnn_teacher", "transformer_teacher")
FUSION_MODES = {
    "single_cnn_teacher",
    "single_transformer_teacher",
    "equal_average",
    "legacy_fixed_class_weight",
    "entropy_only",
    "class_expertise_only",
    "expertise_entropy",
    "full_reliability",
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    resolved = resolve_project_path(path)
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json_if_exists(path: str | Path | None) -> Optional[Dict[str, Any]]:
    if path is None or str(path).strip() == "":
        return None
    resolved = resolve_project_path(path)
    if not resolved.exists():
        return None
    with open(resolved, "r", encoding="utf-8") as f:
        return json.load(f)


def stable_normalize_probs(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = probs.clamp_min(eps)
    return probs / probs.sum(dim=1, keepdim=True).clamp_min(eps)


def soften_probs(probs: torch.Tensor, temperature: float, eps: float = 1e-8) -> torch.Tensor:
    t = max(float(temperature), eps)
    probs = stable_normalize_probs(probs, eps=eps)
    return torch.softmax(torch.log(probs.clamp_min(eps)) / t, dim=1)


def normalized_entropy(probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    probs = stable_normalize_probs(probs, eps=eps)
    c = max(int(probs.shape[1]), 2)
    entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=1)
    return (entropy / math.log(c)).clamp(0.0, 1.0)


def jsd_map(p1: torch.Tensor, p2: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p1 = stable_normalize_probs(p1, eps=eps)
    p2 = stable_normalize_probs(p2, eps=eps)
    m = stable_normalize_probs(0.5 * (p1 + p2), eps=eps)
    kl1 = (p1 * (torch.log(p1.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=1)
    kl2 = (p2 * (torch.log(p2.clamp_min(eps)) - torch.log(m.clamp_min(eps)))).sum(dim=1)
    jsd = 0.5 * (kl1 + kl2)
    return (jsd / math.log(2.0)).clamp(0.0, 1.0)


def _temperature_from_payload(payload: Optional[Mapping[str, Any]], key: str) -> float:
    if not payload:
        return 1.0
    temps = payload.get("temperatures", payload)
    if isinstance(temps, Mapping):
        candidates = [key]
        if key == "cnn_teacher":
            candidates += ["cnn", "teacher1", "teacher_1"]
        elif key == "transformer_teacher":
            candidates += ["transformer", "segformer", "teacher2", "teacher_2"]
        for cand in candidates:
            if cand in temps:
                val = temps[cand]
                if isinstance(val, Mapping):
                    val = val.get("temperature", val.get("best_temperature", 1.0))
                return max(float(val), 1e-6)
    return 1.0


def load_teacher_temperatures(path: str | Path | None) -> Dict[str, float]:
    payload = load_json_if_exists(path)
    return {key: _temperature_from_payload(payload, key) for key in TEACHER_KEYS}


def load_expertise_tensor(
    path: str | Path | None,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    payload = load_json_if_exists(path)
    default = torch.full((2, int(num_classes)), 0.5, dtype=torch.float32, device=device)
    if not payload:
        return default

    data = payload.get("normalized_expertise") or payload.get("expertise") or payload.get("normalized")
    if not isinstance(data, Mapping):
        return default

    rows = []
    for key in TEACHER_KEYS:
        vals = data.get(key)
        if vals is None and key == "cnn_teacher":
            vals = data.get("cnn") or data.get("teacher1")
        if vals is None and key == "transformer_teacher":
            vals = data.get("transformer") or data.get("segformer") or data.get("teacher2")
        if vals is None:
            return default
        rows.append([float(v) for v in vals])
    tensor = torch.tensor(rows, dtype=torch.float32, device=device)
    if tensor.shape != (2, int(num_classes)):
        return default
    tensor = torch.nan_to_num(tensor, nan=0.5, posinf=0.5, neginf=0.5).clamp_min(1e-8)
    return tensor / tensor.sum(dim=0, keepdim=True).clamp_min(1e-8)


def _make_teacher_weight_map(
    probs: Sequence[torch.Tensor],
    fusion_mode: str,
    expertise: torch.Tensor,
    alpha: float,
    beta: float,
    weight_temperature: float,
    legacy_weights: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    if len(probs) != 2:
        raise ValueError("RCHD currently expects exactly two teachers")
    mode = str(fusion_mode).lower()
    if mode not in FUSION_MODES:
        raise ValueError(f"unsupported RCHD fusion_mode: {fusion_mode}")

    p1, p2 = probs
    b, c, h, w = p1.shape
    if mode == "single_cnn_teacher":
        return torch.stack([torch.ones((b, h, w), device=p1.device), torch.zeros((b, h, w), device=p1.device)], dim=1)
    if mode == "single_transformer_teacher":
        return torch.stack([torch.zeros((b, h, w), device=p1.device), torch.ones((b, h, w), device=p1.device)], dim=1)
    if mode in {"equal_average", "legacy_fixed_class_weight"}:
        return torch.full((b, 2, h, w), 0.5, dtype=p1.dtype, device=p1.device)

    entropies = [normalized_entropy(p, eps=eps) for p in probs]
    confidences = [(1.0 - ent).clamp_min(eps) for ent in entropies]
    exp_scores = []
    for idx, p in enumerate(probs):
        exp_map = (p * expertise[idx].view(1, c, 1, 1)).sum(dim=1).clamp_min(eps)
        exp_scores.append(exp_map)

    if mode == "entropy_only":
        score = torch.stack(confidences, dim=1)
    elif mode == "class_expertise_only":
        score = torch.stack(exp_scores, dim=1)
    elif mode == "expertise_entropy":
        score = torch.stack([confidences[i] * exp_scores[i] for i in range(2)], dim=1)
    else:
        score = torch.stack(
            [confidences[i].pow(float(alpha)) * exp_scores[i].pow(float(beta)) for i in range(2)],
            dim=1,
        )
    tau = max(float(weight_temperature), eps)
    return torch.softmax(score / tau, dim=1)


def fuse_teacher_probs(
    cnn_probs: torch.Tensor,
    transformer_probs: torch.Tensor,
    fusion_mode: str = "full_reliability",
    expertise: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 1.0,
    weight_temperature: float = 0.5,
    enable_gate: bool = True,
    disagreement_min_weight: float = 0.1,
    legacy_weights: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    probs = [stable_normalize_probs(cnn_probs, eps=eps), stable_normalize_probs(transformer_probs, eps=eps)]
    num_classes = int(probs[0].shape[1])
    device = probs[0].device
    if expertise is None:
        expertise = torch.full((2, num_classes), 0.5, dtype=probs[0].dtype, device=device)
    else:
        expertise = expertise.to(device=device, dtype=probs[0].dtype)
        expertise = expertise / expertise.sum(dim=0, keepdim=True).clamp_min(eps)

    mode = str(fusion_mode).lower()
    weights = _make_teacher_weight_map(
        probs=probs,
        fusion_mode=mode,
        expertise=expertise,
        alpha=alpha,
        beta=beta,
        weight_temperature=weight_temperature,
        legacy_weights=legacy_weights,
        eps=eps,
    )

    if mode == "legacy_fixed_class_weight":
        if legacy_weights is None:
            legacy_weights = torch.tensor(
                [[0.5, 0.8, 0.8, 0.3], [0.5, 0.2, 0.2, 0.7]],
                dtype=probs[0].dtype,
                device=device,
            )
        legacy_weights = legacy_weights.to(device=device, dtype=probs[0].dtype)
        if legacy_weights.shape != (2, num_classes):
            raise ValueError(
                f"legacy_weights shape must be (2, {num_classes}), got {tuple(legacy_weights.shape)}"
            )
        contrib1 = legacy_weights[0].view(1, num_classes, 1, 1) * probs[0]
        contrib2 = legacy_weights[1].view(1, num_classes, 1, 1) * probs[1]
        fused = contrib1 + contrib2
        denom = fused.sum(dim=1).clamp_min(eps)
        weights = torch.stack(
            [contrib1.sum(dim=1) / denom, contrib2.sum(dim=1) / denom],
            dim=1,
        )
    else:
        fused = weights[:, 0:1] * probs[0] + weights[:, 1:2] * probs[1]
    fused = stable_normalize_probs(fused, eps=eps)

    h1 = normalized_entropy(probs[0], eps=eps)
    h2 = normalized_entropy(probs[1], eps=eps)
    u1 = (1.0 - h1).clamp(0.0, 1.0)
    u2 = (1.0 - h2).clamp(0.0, 1.0)
    disagreement = jsd_map(probs[0], probs[1], eps=eps)
    if enable_gate:
        gate = (1.0 - disagreement) * torch.maximum(u1, u2)
        gate = gate.clamp(float(disagreement_min_weight), 1.0)
    else:
        gate = torch.ones_like(disagreement)

    return {
        "cnn_probs": probs[0],
        "transformer_probs": probs[1],
        "fused_probs": fused,
        "teacher_weights": weights,
        "cnn_weight": weights[:, 0],
        "transformer_weight": weights[:, 1],
        "cnn_entropy": h1,
        "transformer_entropy": h2,
        "disagreement": disagreement,
        "gate": gate,
        "mean_teacher_disagreement": disagreement.mean(),
        "mean_distillation_gate": gate.mean(),
    }


class RCHDTeacherEnsemble:
    """Frozen heterogeneous teachers for reliability-aware distillation."""

    def __init__(
        self,
        cnn_config: str,
        cnn_ckpt: str,
        transformer_config: str,
        transformer_ckpt: str,
        num_classes: int,
        device: torch.device,
        fusion_mode: str = "full_reliability",
        calibration_path: str = "",
        expertise_path: str = "",
        use_calibration: bool = True,
        alpha: float = 1.0,
        beta: float = 1.0,
        weight_temperature: float = 0.5,
        enable_gate: bool = True,
        disagreement_min_weight: float = 0.1,
        legacy_weights_cnn: Optional[Sequence[float]] = None,
        legacy_weights_transformer: Optional[Sequence[float]] = None,
    ):
        self.device = device
        self.num_classes = int(num_classes)
        self.fusion_mode = str(fusion_mode).lower()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.weight_temperature = float(weight_temperature)
        self.enable_gate = bool(enable_gate)
        self.disagreement_min_weight = float(disagreement_min_weight)
        temps = load_teacher_temperatures(calibration_path) if use_calibration else {k: 1.0 for k in TEACHER_KEYS}
        self.cnn_temperature = float(temps["cnn_teacher"])
        self.transformer_temperature = float(temps["transformer_teacher"])
        self.expertise = load_expertise_tensor(expertise_path, num_classes=self.num_classes, device=device)
        self.legacy_weights = None
        if legacy_weights_cnn is not None and legacy_weights_transformer is not None:
            self.legacy_weights = torch.tensor(
                [list(legacy_weights_cnn), list(legacy_weights_transformer)],
                dtype=torch.float32,
                device=device,
            )

        self.cnn_teacher = self._load_teacher(cnn_config, cnn_ckpt, teacher_name="cnn_teacher")
        self.transformer_teacher = self._load_teacher(
            transformer_config, transformer_ckpt, teacher_name="transformer_teacher"
        )

    def _load_teacher(self, config_path: str, ckpt_path: str, teacher_name: str):
        cfg = load_yaml(config_path)
        model = build_model(cfg["model"], num_classes=self.num_classes).to(self.device)
        ckpt = resolve_project_path(ckpt_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"{teacher_name} checkpoint not found: {ckpt}")
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        model.load_state_dict(state, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    @staticmethod
    def _extract_logits(outputs):
        if isinstance(outputs, dict):
            if "out" in outputs:
                return outputs["out"]
            if "logits" in outputs:
                return outputs["logits"]
        return outputs

    @torch.no_grad()
    def infer(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        cnn_logits = self._extract_logits(self.cnn_teacher(images))
        transformer_logits = self._extract_logits(self.transformer_teacher(images))
        cnn_probs = torch.softmax(cnn_logits / max(self.cnn_temperature, 1e-6), dim=1)
        transformer_probs = torch.softmax(
            transformer_logits / max(self.transformer_temperature, 1e-6), dim=1
        )
        return fuse_teacher_probs(
            cnn_probs=cnn_probs,
            transformer_probs=transformer_probs,
            fusion_mode=self.fusion_mode,
            expertise=self.expertise,
            alpha=self.alpha,
            beta=self.beta,
            weight_temperature=self.weight_temperature,
            enable_gate=self.enable_gate,
            disagreement_min_weight=self.disagreement_min_weight,
            legacy_weights=self.legacy_weights,
        )
