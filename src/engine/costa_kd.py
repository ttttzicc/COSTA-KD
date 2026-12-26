from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.losses import MultiClassDiceLoss
from src.engine.rchd import normalized_entropy, stable_normalize_probs
from src.engine.rchd_v2 import resize_logits
from src.engine.rchd_v3 import RCHDTeacherProviderV3
from src.utils.pathing import resolve_project_path


COALITION_NAMES = ("local", "global", "joint")


def extract_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, Mapping):
        if "out" in outputs:
            return outputs["out"]
        if "logits" in outputs:
            return outputs["logits"]
    return outputs


def _finite_scalar(value: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    if torch.isfinite(value.detach()).all():
        return value
    return fallback * 0.0


def _masked_mean(value: torch.Tensor, mask: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    weights = mask.float()
    denom = weights.sum()
    if denom <= 0:
        return value.sum() * 0.0 + float(default)
    return (value.float() * weights).sum() / denom.clamp_min(1.0)


def _one_hot(target: torch.Tensor, num_classes: int, ignore_index: int) -> torch.Tensor:
    safe = target.long().clone()
    safe[safe == int(ignore_index)] = 0
    return F.one_hot(safe, num_classes=int(num_classes)).permute(0, 3, 1, 2).float()


def _teacher_probs_from_logits(logits: torch.Tensor, temperature: float, eps: float = 1e-8) -> torch.Tensor:
    return stable_normalize_probs(torch.softmax(logits / max(float(temperature), eps), dim=1), eps=eps).detach()


def _normalize_logits_per_pixel(logits: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    centered = logits - logits.mean(dim=1, keepdim=True)
    scale = centered.square().mean(dim=1, keepdim=True).sqrt().clamp_min(eps)
    return centered / scale


def _grad_vector(
    loss: torch.Tensor,
    params: Sequence[nn.Parameter],
    retain_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not params:
        dev = loss.device
        return torch.zeros(1, device=dev), torch.zeros(1, device=dev)
    if not loss.requires_grad:
        total = sum(int(param.numel()) for param in params)
        return torch.zeros(max(total, 1), device=loss.device, dtype=torch.float32), loss.new_tensor(0.0)
    grads = torch.autograd.grad(
        loss,
        list(params),
        retain_graph=retain_graph,
        create_graph=False,
        allow_unused=True,
    )
    flat: List[torch.Tensor] = []
    used = loss.new_tensor(0.0)
    for param, grad in zip(params, grads):
        if grad is None:
            flat.append(torch.zeros(param.numel(), device=loss.device, dtype=torch.float32))
            continue
        g = torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(-1)
        flat.append(g)
        used = used + 1.0
    if not flat:
        return torch.zeros(1, device=loss.device), used
    return torch.cat(flat, dim=0), used


def _cosine_from_vectors(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    denom = a.norm() * b.norm()
    if float(denom.detach().item()) <= eps:
        return a.new_tensor(0.0)
    return torch.dot(a, b) / denom.clamp_min(eps)


def _sample_subset(values: Sequence[str], k: int, include_original: bool = True) -> List[str]:
    pool = [str(v) for v in values if str(v)]
    if include_original and "original" not in pool:
        pool.insert(0, "original")
    if k <= 0 or k >= len(pool):
        return pool
    fixed = ["original"] if include_original and "original" in pool else []
    rest = [v for v in pool if v not in fixed]
    random.shuffle(rest)
    return fixed + rest[: max(0, int(k) - len(fixed))]


def apply_label_preserving_environment(images: torch.Tensor, name: str) -> Tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Return transformed images and an inverse function for logits/probability maps.

    Photometric perturbations keep the spatial frame unchanged. Flip transforms
    are explicitly inverted so teacher, student and labels remain aligned.
    """

    name = str(name or "original").lower()
    if name == "original":
        return images, lambda x: x
    if name == "horizontal_flip":
        return torch.flip(images, dims=(-1,)), lambda x: torch.flip(x, dims=(-1,))
    if name == "vertical_flip":
        return torch.flip(images, dims=(-2,)), lambda x: torch.flip(x, dims=(-2,))
    if name == "brightness":
        return images + 0.08, lambda x: x
    if name == "gamma":
        x = images - images.amin(dim=(-2, -1), keepdim=True)
        x = x / x.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        x = x.clamp(0.0, 1.0).pow(1.15)
        return x * 2.0 - 1.0, lambda y: y
    if name == "saturation":
        gray = images.mean(dim=1, keepdim=True)
        return gray + 1.15 * (images - gray), lambda x: x
    if name in {"blur", "mild_blur"}:
        return F.avg_pool2d(images, kernel_size=3, stride=1, padding=1), lambda x: x
    if name in {"low_resolution", "downsample"}:
        h, w = images.shape[-2:]
        small = F.interpolate(images, scale_factor=0.5, mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False), lambda x: x
    if name in {"fourier", "fourier_style"}:
        # Lightweight amplitude smoothing; phase is preserved, so labels remain unchanged.
        fft = torch.fft.rfft2(images.float(), norm="ortho")
        amp = torch.abs(fft)
        phase = fft / amp.clamp_min(1e-6)
        amp_smooth = F.avg_pool2d(amp, kernel_size=3, stride=1, padding=1)
        out = torch.fft.irfft2(amp_smooth * phase, s=images.shape[-2:], norm="ortho")
        return out.to(dtype=images.dtype), lambda x: x
    if name in {"color_jitter", "color"}:
        gains = torch.tensor([1.05, 0.96, 1.02], device=images.device, dtype=images.dtype).view(1, 3, 1, 1)
        return images * gains, lambda x: x
    if name == "mild_haze":
        return images * 0.85 + 0.10, lambda x: x
    raise ValueError(f"unsupported COSTA-KD environment: {name}")


class COSTAKDTeacherProvider(RCHDTeacherProviderV3):
    cache_version = "costa_kd_logits_v1"
    rchd_version = "COSTA-KD-v4"


class StudentFeatureHook:
    def __init__(self, feature_layer: str = "auto"):
        self.feature_layer = str(feature_layer or "auto")
        self.handle = None
        self.feature: Optional[torch.Tensor] = None
        self.module_name = ""

    def _tensor_from_output(self, output: Any) -> Optional[torch.Tensor]:
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, Mapping):
            for key in ("out", "features", "last_hidden_state"):
                value = output.get(key)
                if isinstance(value, torch.Tensor) and value.dim() == 4:
                    return value
            tensors = [v for v in output.values() if isinstance(v, torch.Tensor) and v.dim() == 4]
            return tensors[-1] if tensors else None
        if isinstance(output, (list, tuple)):
            tensors = [v for v in output if isinstance(v, torch.Tensor) and v.dim() == 4]
            return tensors[-1] if tensors else None
        return None

    def _select_module(self, model: nn.Module) -> Tuple[str, nn.Module]:
        modules = dict(model.named_modules())
        if self.feature_layer != "auto":
            if self.feature_layer not in modules:
                raise KeyError(f"student feature_layer not found: {self.feature_layer}")
            return self.feature_layer, modules[self.feature_layer]
        for name in ("model.backbone", "model.encoder", "backbone", "encoder"):
            if name in modules:
                return name, modules[name]
        candidates = [(name, module) for name, module in modules.items() if isinstance(module, nn.Conv2d)]
        if len(candidates) < 2:
            raise RuntimeError("cannot auto-select a 4D student feature layer; set fsa.student_feature_layer")
        return candidates[-2]

    def attach(self, model: nn.Module) -> None:
        if self.handle is not None:
            return
        self.module_name, module = self._select_module(model)

        def hook(_module, _inputs, output):
            tensor = self._tensor_from_output(output)
            if tensor is not None:
                self.feature = tensor

        self.handle = module.register_forward_hook(hook)
        print(f"[COSTA-KD][FSA] student feature hook attached: {self.module_name}")


class FoundationFeatureProvider(nn.Module):
    def __init__(
        self,
        enabled: bool,
        model_name: str,
        feature_layer: str = "auto",
        input_size: Optional[Sequence[int]] = None,
        cache_features: bool = False,
        cache_dir: str = "",
        normalize_features: bool = True,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.model_name = str(model_name or "identity_pool")
        self.feature_layer = str(feature_layer or "auto")
        self.input_size = tuple(int(v) for v in input_size) if input_size is not None else None
        self.cache_features = bool(cache_features)
        self.cache_dir = resolve_project_path(cache_dir) if cache_dir else None
        self.normalize_features = bool(normalize_features)
        self.model: Optional[nn.Module] = None
        if not self.enabled:
            return
        if self.model_name.lower() in {"identity_pool", "mock", "mock_pool"}:
            print("[COSTA-KD][FSA] foundation_model=identity_pool; this is for offline smoke/debug, not a DINOv2 prior.")
            return
        if self.model_name.lower().startswith("dinov2"):
            try:
                self.model = torch.hub.load("facebookresearch/dinov2", self.model_name)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "DINOv2 foundation model could not be loaded. "
                    "Use foundation_model_name=identity_pool only for smoke tests, "
                    "or install/provide DINOv2 weights before FSA training. "
                    f"Original error: {exc}"
                ) from exc
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)
            print(f"[COSTA-KD][FSA] DINOv2 foundation loaded: {self.model_name}")
            return
        raise ValueError(f"unsupported foundation_model_name: {self.model_name}")

    @staticmethod
    def _cache_key(path: str, shape: Sequence[int]) -> str:
        payload = f"{path}|{tuple(int(v) for v in shape)}"
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()

    def _load_cache(self, image_paths: Optional[Sequence[str]], images: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.cache_features or self.cache_dir is None or not image_paths:
            return None
        feats = []
        for path in image_paths:
            cache_path = self.cache_dir / f"{self._cache_key(str(path), images.shape[-2:])}.pt"
            if not cache_path.exists():
                return None
            feats.append(torch.load(cache_path, map_location=images.device, weights_only=False)["features"].float())
        return torch.stack(feats, dim=0).to(device=images.device)

    def _save_cache(self, image_paths: Optional[Sequence[str]], images: torch.Tensor, features: torch.Tensor) -> None:
        if not self.cache_features or self.cache_dir is None or not image_paths:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for idx, path in enumerate(image_paths):
            cache_path = self.cache_dir / f"{self._cache_key(str(path), images.shape[-2:])}.pt"
            torch.save(
                {
                    "features": features[idx].detach().cpu().half(),
                    "metadata": {
                        "image_path": str(path),
                        "foundation_model_name": self.model_name,
                        "note": "Valid only when image preprocessing and geometry match the cached run.",
                    },
                },
                cache_path,
            )

    @torch.no_grad()
    def forward(self, images: torch.Tensor, image_paths: Optional[Sequence[str]] = None) -> torch.Tensor:
        if not self.enabled:
            raise RuntimeError("FoundationFeatureProvider.forward called while disabled")
        cached = self._load_cache(image_paths, images)
        if cached is not None:
            return cached
        if self.model is None:
            h = max(1, images.shape[-2] // 16)
            w = max(1, images.shape[-1] // 16)
            feats = F.adaptive_avg_pool2d(images.float(), output_size=(h, w))
            if self.normalize_features:
                feats = F.normalize(feats, dim=1)
            self._save_cache(image_paths, images, feats)
            return feats.detach()

        x = images.float()
        if self.input_size is not None and tuple(x.shape[-2:]) != self.input_size:
            x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        if hasattr(self.model, "forward_features"):
            out = self.model.forward_features(x)
            if isinstance(out, Mapping) and "x_norm_patchtokens" in out:
                tokens = out["x_norm_patchtokens"]
                n = int(tokens.shape[1])
                side = int(math.sqrt(n))
                if side * side != n:
                    raise RuntimeError(f"DINOv2 patch token count is not square: {n}")
                feats = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side)
            else:
                feats = extract_logits(out)
        else:
            feats = self.model(x)
        if not isinstance(feats, torch.Tensor) or feats.dim() != 4:
            raise RuntimeError(f"foundation model returned unsupported feature shape: {type(feats)}")
        if self.normalize_features:
            feats = F.normalize(feats.float(), dim=1)
        self._save_cache(image_paths, images, feats)
        return feats.detach()


class FoundationStructuralAssimilation(nn.Module):
    def __init__(
        self,
        enabled: bool,
        student_feature_channels: int,
        projection_dim: int,
        local_radius: int,
        num_local_pairs: int,
        num_global_pairs: int,
        pair_mode: str = "mixed",
        normalize_features: bool = True,
        spatial_align: str = "foundation",
        warmup_epochs: int = 0,
        loss_weight: float = 0.0,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.local_radius = int(local_radius)
        self.num_local_pairs = int(num_local_pairs)
        self.num_global_pairs = int(num_global_pairs)
        self.pair_mode = str(pair_mode or "mixed").lower()
        self.normalize_features = bool(normalize_features)
        self.spatial_align = str(spatial_align or "foundation").lower()
        self.warmup_epochs = int(warmup_epochs)
        self.loss_weight = float(loss_weight)
        self.projection = nn.Conv2d(int(student_feature_channels), int(projection_dim), kernel_size=1)

    def current_weight(self, epoch: int) -> float:
        if not self.enabled or self.loss_weight <= 0:
            return 0.0
        if self.warmup_epochs <= 0:
            return self.loss_weight
        progress = min(max(float(epoch), 0.0) / float(self.warmup_epochs), 1.0)
        return self.loss_weight * progress

    def _sample_pairs(self, h: int, w: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        idx_a: List[torch.Tensor] = []
        idx_b: List[torch.Tensor] = []
        if self.pair_mode in {"local", "mixed", "local_global"} and self.num_local_pairs > 0:
            n = int(self.num_local_pairs)
            y = torch.randint(0, h, (n,), device=device)
            x = torch.randint(0, w, (n,), device=device)
            radius = max(1, int(self.local_radius))
            dy = torch.randint(-radius, radius + 1, (n,), device=device)
            dx = torch.randint(-radius, radius + 1, (n,), device=device)
            y2 = (y + dy).clamp(0, h - 1)
            x2 = (x + dx).clamp(0, w - 1)
            idx_a.append(y * w + x)
            idx_b.append(y2 * w + x2)
        if self.pair_mode in {"global", "mixed", "local_global"} and self.num_global_pairs > 0:
            n = int(self.num_global_pairs)
            total = h * w
            idx_a.append(torch.randint(0, total, (n,), device=device))
            idx_b.append(torch.randint(0, total, (n,), device=device))
        if not idx_a:
            return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)
        return torch.cat(idx_a, dim=0), torch.cat(idx_b, dim=0)

    def forward(self, student_feature: torch.Tensor, foundation_feature: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.enabled:
            zero = student_feature.sum() * 0.0
            return zero, {"fsa_pair_count": zero.detach(), "fsa_relation_error": zero.detach()}
        s = self.projection(student_feature.float())
        v = foundation_feature.detach().float()
        if self.spatial_align == "student":
            v = F.interpolate(v, size=s.shape[-2:], mode="bilinear", align_corners=False)
        else:
            s = F.interpolate(s, size=v.shape[-2:], mode="bilinear", align_corners=False)
        if self.normalize_features:
            s = F.normalize(s, dim=1)
            v = F.normalize(v, dim=1)
        b, _, h, w = s.shape
        idx_a, idx_b = self._sample_pairs(h, w, s.device)
        if idx_a.numel() == 0:
            zero = s.sum() * 0.0
            return zero, {"fsa_pair_count": zero.detach(), "fsa_relation_error": zero.detach()}
        s_flat = s.flatten(2).transpose(1, 2)
        v_flat = v.flatten(2).transpose(1, 2)
        losses = []
        errors = []
        for bi in range(b):
            s_a = s_flat[bi, idx_a]
            s_b = s_flat[bi, idx_b]
            v_a = v_flat[bi, idx_a]
            v_b = v_flat[bi, idx_b]
            a_s = (s_a * s_b).sum(dim=1)
            a_v = (v_a * v_b).sum(dim=1)
            losses.append(F.smooth_l1_loss(a_s, a_v.detach(), reduction="mean"))
            errors.append((a_s.detach() - a_v.detach()).abs().mean())
        loss = torch.stack(losses).mean()
        err = torch.stack(errors).mean()
        return loss, {
            "fsa_pair_count": torch.tensor(float(idx_a.numel() * b), device=s.device),
            "fsa_relation_error": err.detach(),
        }


class TopologyDistillationProxy(nn.Module):
    """Differentiable topology proxy used when a PH backend is not installed.

    This is not Dice: it compares threshold-filtration adjacency and soft-hole
    profiles on downsampled probability maps. It preserves the PGTD interface so
    a true persistent-homology backend can replace it later.
    """

    def __init__(
        self,
        enabled: bool,
        topology_backend: str,
        num_classes: int,
        ignore_index: int,
        confidence_threshold: float,
        persistence_threshold: float,
        num_thresholds: int,
        downsample_size: Sequence[int],
        apply_every_n_steps: int,
        loss_weight: float,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.enabled = bool(enabled)
        self.topology_backend = str(topology_backend or "proxy_connectivity").lower()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.confidence_threshold = float(confidence_threshold)
        self.persistence_threshold = float(persistence_threshold)
        self.num_thresholds = int(num_thresholds)
        self.downsample_size = tuple(int(v) for v in downsample_size)
        self.apply_every_n_steps = max(1, int(apply_every_n_steps))
        self.loss_weight = float(loss_weight)
        if class_weights is None:
            class_weights = [1.0] * self.num_classes
        if len(class_weights) != self.num_classes:
            raise ValueError("topology class_weights length must equal num_classes")
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        if self.topology_backend not in {"proxy", "proxy_connectivity", "soft_filtration"}:
            raise RuntimeError(
                f"topology_backend={self.topology_backend} is not available in this environment. "
                "Use proxy_connectivity or install a PH backend and extend TopologyDistillationProxy."
            )

    def should_apply(self, global_step: int) -> bool:
        return bool(self.enabled and self.loss_weight > 0 and int(global_step) % self.apply_every_n_steps == 0)

    @staticmethod
    def _adjacency(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_adj = x[..., :, 1:] * x[..., :, :-1]
        v_adj = x[..., 1:, :] * x[..., :-1, :]
        return h_adj, v_adj

    @staticmethod
    def _soft_hole_signal(x: torch.Tensor) -> torch.Tensor:
        closed = -F.max_pool2d(-F.max_pool2d(x, kernel_size=3, stride=1, padding=1), kernel_size=3, stride=1, padding=1)
        return (closed - x).clamp_min(0.0)

    def forward(
        self,
        student_probs: torch.Tensor,
        teacher_probs: torch.Tensor,
        target: torch.Tensor,
        global_step: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.should_apply(global_step):
            zero = student_probs.sum() * 0.0
            return zero, {"topology_active": zero.detach(), "topology_threshold_count": zero.detach()}
        s = F.interpolate(student_probs.float(), size=self.downsample_size, mode="bilinear", align_corners=False)
        t = F.interpolate(teacher_probs.detach().float(), size=self.downsample_size, mode="bilinear", align_corners=False)
        valid = (target != self.ignore_index).float().unsqueeze(1)
        valid = F.interpolate(valid, size=self.downsample_size, mode="nearest")
        conf = t.max(dim=1, keepdim=True).values
        confident = (conf >= self.confidence_threshold).float() * valid
        thresholds = torch.linspace(
            max(0.05, self.persistence_threshold),
            0.95,
            steps=max(1, self.num_thresholds),
            device=s.device,
            dtype=s.dtype,
        )
        losses = []
        used = 0
        bandwidth = 0.05
        weights = self.class_weights.to(s.device, dtype=s.dtype)
        for c in range(self.num_classes):
            class_mask = confident[:, :1] * (t[:, c : c + 1] >= self.confidence_threshold).float()
            if float(class_mask.sum().detach().item()) <= 1.0:
                continue
            for thr in thresholds:
                st = torch.sigmoid((s[:, c : c + 1] - thr) / bandwidth)
                tt = torch.sigmoid((t[:, c : c + 1] - thr) / bandwidth).detach()
                sh, sv = self._adjacency(st)
                th, tv = self._adjacency(tt)
                mh = class_mask[..., :, 1:] * class_mask[..., :, :-1]
                mv = class_mask[..., 1:, :] * class_mask[..., :-1, :]
                adj_loss = (F.smooth_l1_loss(sh * mh, th * mh, reduction="sum") / mh.sum().clamp_min(1.0))
                adj_loss = adj_loss + (F.smooth_l1_loss(sv * mv, tv * mv, reduction="sum") / mv.sum().clamp_min(1.0))
                hole_loss = F.smooth_l1_loss(
                    self._soft_hole_signal(st) * class_mask,
                    self._soft_hole_signal(tt) * class_mask,
                    reduction="sum",
                ) / class_mask.sum().clamp_min(1.0)
                losses.append(weights[c] * (adj_loss + 0.25 * hole_loss))
                used += 1
        if not losses:
            zero = student_probs.sum() * 0.0
            return zero, {"topology_active": zero.detach(), "topology_threshold_count": zero.detach()}
        loss = torch.stack(losses).mean()
        return loss, {
            "topology_active": torch.tensor(1.0, device=s.device),
            "topology_threshold_count": torch.tensor(float(used), device=s.device),
        }


class COSTAKDLoss(nn.Module):
    requires_costa_kd = True
    deployment_student_only = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        class_names: Optional[Sequence[str]] = None,
        stage: str = "B",
        lambda_ce: float = 1.0,
        lambda_dice: float = 1.0,
        temperature: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
        fsa: Optional[Mapping[str, Any]] = None,
        scur: Optional[Mapping[str, Any]] = None,
        pgtd: Optional[Mapping[str, Any]] = None,
        robust_consistency: Optional[Mapping[str, Any]] = None,
        gradient_diagnostics: Optional[Mapping[str, Any]] = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = [str(v) for v in (class_names or [str(i) for i in range(num_classes)])]
        self.stage = str(stage or "B").upper()
        self.lambda_ce = float(lambda_ce)
        self.lambda_dice = float(lambda_dice)
        self.temperature = float(temperature)
        if class_weights is not None:
            if len(class_weights) != self.num_classes:
                raise ValueError("class_weights length must equal num_classes")
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None
        self.dice = MultiClassDiceLoss(
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            class_weights=class_weights,
        )

        fsa_cfg = dict(fsa or {})
        self.fsa_enabled = bool(fsa_cfg.get("enabled", False))
        self.feature_hook = StudentFeatureHook(str(fsa_cfg.get("student_feature_layer", "auto")))
        self.foundation = FoundationFeatureProvider(
            enabled=self.fsa_enabled,
            model_name=str(fsa_cfg.get("foundation_model_name", "dinov2_vits14")),
            feature_layer=str(fsa_cfg.get("feature_layer", "auto")),
            input_size=fsa_cfg.get("foundation_input_size"),
            cache_features=bool(fsa_cfg.get("cache_features", False)),
            cache_dir=str(fsa_cfg.get("cache_dir", "weights/cache")),
            normalize_features=bool(fsa_cfg.get("normalize_features", True)),
        )
        self.fsa = FoundationStructuralAssimilation(
            enabled=self.fsa_enabled,
            student_feature_channels=int(fsa_cfg.get("student_feature_channels", 2048)),
            projection_dim=int(fsa_cfg.get("projection_dim", 128)),
            local_radius=int(fsa_cfg.get("local_radius", 3)),
            num_local_pairs=int(fsa_cfg.get("num_local_pairs", 512)),
            num_global_pairs=int(fsa_cfg.get("num_global_pairs", 512)),
            pair_mode=str(fsa_cfg.get("pair_mode", "mixed")),
            normalize_features=bool(fsa_cfg.get("normalize_features", True)),
            spatial_align=str(fsa_cfg.get("spatial_align", "foundation")),
            warmup_epochs=int(fsa_cfg.get("warmup_epochs", 5)),
            loss_weight=float(fsa_cfg.get("loss_weight", 0.0)),
        )

        scur_cfg = dict(scur or {})
        self.scur_enabled = bool(scur_cfg.get("enabled", False))
        self.lambda_coal = float(scur_cfg.get("loss_weight", scur_cfg.get("lambda_coal", 0.0)))
        self.routing_mode = str(scur_cfg.get("routing_mode", "scur")).lower()
        self.route_temperature = float(scur_cfg.get("temperature", scur_cfg.get("tau_route", 0.5)))
        self.route_min_probability = float(scur_cfg.get("minimum_probability", 0.0))
        self.route_top_k = int(scur_cfg.get("top_k_coalition", 0))
        self.hard_routing = bool(scur_cfg.get("hard_routing", False))
        self.stop_gradient_routing = bool(scur_cfg.get("stop_gradient_routing", True))
        self.use_joint_coalition = bool(scur_cfg.get("use_joint_coalition", True))
        self.use_interaction = bool(scur_cfg.get("use_interaction", True))
        self.utility_mode = str(scur_cfg.get("utility_mode", "cosine")).lower()
        self.proxy_parameter_selector = str(scur_cfg.get("proxy_parameter_selector", "classifier,segmentation_head,head")).lower()
        self.max_proxy_tensors = int(scur_cfg.get("max_proxy_tensors", 8))
        self.variance_penalty = float(scur_cfg.get("variance_penalty", 0.5))
        self.robust_mode = str(scur_cfg.get("robust_mode", "mean_variance")).lower()
        self.cvar_alpha = float(scur_cfg.get("cvar_alpha", 0.3))
        self.environment_names = [str(v) for v in scur_cfg.get("environment_names", ["original"])]
        self.num_environments_per_batch = int(scur_cfg.get("num_environments_per_batch", 1))
        self.use_original_environment = bool(scur_cfg.get("use_original_environment", True))
        self.ema_routing = float(scur_cfg.get("ema_routing", 0.0))
        self.reliability_components = [str(v).lower() for v in scur_cfg.get("reliability_components", ["entropy"])]
        self.learnable_router = bool(scur_cfg.get("learnable_router", False))
        self.router_affine = nn.Linear(3, 3, bias=True)
        with torch.no_grad():
            self.router_affine.weight.copy_(torch.eye(3))
            self.router_affine.bias.zero_()
        if not self.learnable_router:
            for param in self.router_affine.parameters():
                param.requires_grad_(False)
        self.register_buffer("route_probs_ema", torch.full((3,), 1.0 / 3.0, dtype=torch.float32))

        pgtd_cfg = dict(pgtd or {})
        self.pgtd = TopologyDistillationProxy(
            enabled=bool(pgtd_cfg.get("enabled", False)),
            topology_backend=str(pgtd_cfg.get("topology_backend", "proxy_connectivity")),
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            confidence_threshold=float(pgtd_cfg.get("confidence_threshold", 0.7)),
            persistence_threshold=float(pgtd_cfg.get("persistence_threshold", 0.3)),
            num_thresholds=int(pgtd_cfg.get("num_thresholds", 4)),
            downsample_size=pgtd_cfg.get("downsample_size", [128, 128]),
            apply_every_n_steps=int(pgtd_cfg.get("apply_every_n_steps", 4)),
            loss_weight=float(pgtd_cfg.get("loss_weight", 0.0)),
            class_weights=pgtd_cfg.get("class_weights"),
        )

        cons_cfg = dict(robust_consistency or {})
        self.cons_enabled = bool(cons_cfg.get("enabled", False))
        self.lambda_cons = float(cons_cfg.get("loss_weight", 0.0))
        self.cons_environment = str(cons_cfg.get("environment", "brightness"))

        grad_cfg = dict(gradient_diagnostics or {})
        self.gradient_diagnostics = bool(grad_cfg.get("enabled", False))
        self.gradient_diag_interval = max(1, int(grad_cfg.get("interval", 50)))
        self.conflict_resolution = str(grad_cfg.get("conflict_resolution", "none")).lower()
        self.conflict_threshold = float(grad_cfg.get("conflict_threshold", -0.1))

        self.global_step = 0
        self.current_epoch = 1
        self._reset_epoch_accumulators()

    def prepare_model(self, model: nn.Module) -> None:
        if self.fsa_enabled:
            self.feature_hook.attach(model)

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def _reset_epoch_accumulators(self) -> None:
        self._epoch_count = 0
        self._sum_utility = torch.zeros(3, dtype=torch.float64)
        self._sum_stable_utility = torch.zeros(3, dtype=torch.float64)
        self._sum_route = torch.zeros(3, dtype=torch.float64)
        self._sum_grad_norm = torch.zeros(4, dtype=torch.float64)
        self._sum_sckd_gate = torch.zeros(4, dtype=torch.float64)
        self._sum_sckd_cosine = torch.zeros(2, dtype=torch.float64)
        self._sum_interaction = 0.0
        self._sum_route_entropy = 0.0
        self._sum_conflict = {}

    def _safe_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return F.cross_entropy(logits, target.long(), weight=weight, ignore_index=self.ignore_index)

    def _supervised_losses(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ce = self._safe_ce(logits, target)
        dice = self.dice(logits, target)
        return ce, dice

    def _teacher_logits(self, teacher_info: Mapping[str, Any], key: str, size: Tuple[int, int]) -> torch.Tensor:
        source = teacher_info.get("logits", teacher_info)
        if key not in source:
            raise KeyError(f"COSTA-KD teacher_info missing key: {key}")
        return resize_logits(source[key], size)

    def _teacher_distributions(self, teacher_info: Mapping[str, Any], size: Tuple[int, int]) -> Dict[str, torch.Tensor]:
        z_l = self._teacher_logits(teacher_info, "local_original", size).float()
        z_g = self._teacher_logits(teacher_info, "global_original", size).float()
        q_l = _teacher_probs_from_logits(z_l, self.temperature)
        q_g = _teacher_probs_from_logits(z_g, self.temperature)
        rel_l = 1.0 - normalized_entropy(q_l).clamp(0.0, 1.0)
        rel_g = 1.0 - normalized_entropy(q_g).clamp(0.0, 1.0)
        if "student_gap" in self.reliability_components:
            # Filled in the caller when student probabilities are available.
            pass
        z_joint = rel_l.unsqueeze(1) * _normalize_logits_per_pixel(z_l) + rel_g.unsqueeze(1) * _normalize_logits_per_pixel(z_g)
        q_joint = stable_normalize_probs(torch.softmax(z_joint / max(self.temperature, 1e-8), dim=1))
        return {
            "local_logits": z_l.detach(),
            "global_logits": z_g.detach(),
            "q_local": q_l.detach(),
            "q_global": q_g.detach(),
            "q_joint": q_joint.detach(),
            "rel_local": rel_l.detach(),
            "rel_global": rel_g.detach(),
        }

    def _kl_loss(self, student_logits: torch.Tensor, target: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
        valid = (target != self.ignore_index).float()
        if valid.sum() <= 0:
            return student_logits.sum() * 0.0
        t = max(self.temperature, 1e-8)
        logp = F.log_softmax(student_logits / t, dim=1)
        kl = F.kl_div(logp, teacher_probs.detach(), reduction="none").sum(dim=1)
        return (kl * valid).sum() / valid.sum().clamp_min(1.0) * (t * t)

    def _select_proxy_params(self, model: Optional[nn.Module]) -> List[nn.Parameter]:
        if model is None:
            return []
        selectors = [v.strip() for v in self.proxy_parameter_selector.split(",") if v.strip()]
        selected: List[nn.Parameter] = []
        seen = set()
        named = list(model.named_parameters())
        for name, param in named:
            if not param.requires_grad:
                continue
            lname = name.lower()
            if selectors and not any(sel in lname for sel in selectors):
                continue
            if id(param) not in seen:
                selected.append(param)
                seen.add(id(param))
            if len(selected) >= self.max_proxy_tensors:
                return selected
        if selected:
            return selected
        for _name, param in reversed(named):
            if param.requires_grad and id(param) not in seen:
                selected.append(param)
                seen.add(id(param))
            if len(selected) >= self.max_proxy_tensors:
                break
        return selected

    def _utility_from_grads(self, g_meta: torch.Tensor, g_kd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dot = torch.dot(g_meta, g_kd)
        meta_norm = g_meta.norm()
        kd_norm = g_kd.norm()
        if self.utility_mode == "dot":
            utility = dot
        elif self.utility_mode == "normalized_dot":
            utility = dot / meta_norm.clamp_min(1e-8)
        else:
            utility = dot / (meta_norm * kd_norm).clamp_min(1e-8)
        angle = _cosine_from_vectors(g_meta, g_kd)
        utility = torch.nan_to_num(utility.float(), nan=0.0, posinf=0.0, neginf=0.0)
        return utility, angle.detach()

    def _route_from_utilities(self, utilities: torch.Tensor) -> torch.Tensor:
        route_logits = utilities.float()
        if self.use_joint_coalition:
            if self.learnable_router:
                route_logits = self.router_affine(route_logits.view(1, 3)).view(3)
            if self.route_top_k > 0 and self.route_top_k < 3:
                topk = torch.topk(route_logits, k=self.route_top_k).indices
                mask = torch.ones_like(route_logits, dtype=torch.bool)
                mask[topk] = False
                route_logits = route_logits.masked_fill(mask, -1e4)
            probs = torch.softmax(route_logits / max(self.route_temperature, 1e-8), dim=0)
            if self.hard_routing:
                hard = torch.zeros_like(probs)
                hard[int(torch.argmax(probs).item())] = 1.0
                probs = hard - probs.detach() + probs
            if self.route_min_probability > 0:
                m = min(self.route_min_probability, 1.0 / 3.0 - 1e-6)
                probs = probs * (1.0 - 3.0 * m) + m
            if self.ema_routing > 0:
                with torch.no_grad():
                    self.route_probs_ema.mul_(self.ema_routing).add_(probs.detach(), alpha=1.0 - self.ema_routing)
                probs = self.route_probs_ema.to(probs.device)
            if self.stop_gradient_routing:
                probs = probs.detach()
            return probs

        active_logits = route_logits[:2].clone()
        active_probs = torch.softmax(active_logits / max(self.route_temperature, 1e-8), dim=0)
        if self.route_min_probability > 0:
            m = min(self.route_min_probability, 0.5 - 1e-6)
            active_probs = active_probs * (1.0 - 2.0 * m) + m
        probs = torch.zeros_like(route_logits)
        probs[:2] = active_probs
        probs[2] = 0.0
        probs[:2] = probs[:2] / probs[:2].sum().clamp_min(1e-8)
        if self.stop_gradient_routing:
            probs = probs.detach()
        return probs

    def _sckd_gate_route_from_utilities(self, utilities: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        route = torch.zeros_like(utilities.float())
        gates = (utilities[:2].float() > 0.0).to(route.dtype)
        route[:2] = gates / gates.sum().clamp_min(1.0)
        return route, gates

    def _scur_for_logits(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Mapping[str, Any],
        model: Optional[nn.Module],
    ) -> Dict[str, Any]:
        size = tuple(int(v) for v in logits.shape[-2:])
        tdist = self._teacher_distributions(teacher_info, size=size)
        kd_local = self._kl_loss(logits, target, tdist["q_local"])
        kd_global = self._kl_loss(logits, target, tdist["q_global"])
        kd_joint = self._kl_loss(logits, target, tdist["q_joint"])
        kd_losses = [kd_local, kd_global, kd_joint]
        if self.routing_mode in {"sckd_hard_gate", "sckd_hard_gating", "sckd_style_hard_gate", "sckd_style_hard_gating"}:
            zero = torch.zeros((), device=logits.device)
            if not torch.is_grad_enabled() or not self.scur_enabled or self.lambda_coal <= 0:
                route = torch.zeros(3, device=logits.device)
                return {
                    "kd_losses": kd_losses,
                    "utilities": torch.zeros(3, device=logits.device),
                    "angles": torch.zeros(3, device=logits.device),
                    "grad_norms": torch.zeros(4, device=logits.device),
                    "route": route,
                    "teacher_probs": tdist,
                    "interaction": zero,
                    "sckd_gates": torch.zeros(2, device=logits.device),
                    "sckd_both_on": zero,
                    "sckd_all_off": torch.ones((), device=logits.device),
                }
            proxy_params = self._select_proxy_params(model)
            meta_ce, meta_dice = self._supervised_losses(logits, target)
            meta = self.lambda_ce * meta_ce + self.lambda_dice * meta_dice
            g_meta, _ = _grad_vector(meta, proxy_params, retain_graph=True)
            utilities = []
            grad_norms = [g_meta.norm().detach()]
            for loss in kd_losses[:2]:
                g_kd, _ = _grad_vector(loss, proxy_params, retain_graph=True)
                cosine = _cosine_from_vectors(g_meta, g_kd)
                utilities.append(torch.nan_to_num(cosine.float(), nan=0.0, posinf=0.0, neginf=0.0))
                grad_norms.append(g_kd.norm().detach())
            utilities_t = torch.stack([utilities[0], utilities[1], zero])
            route, gates = self._sckd_gate_route_from_utilities(utilities_t)
            both_on = gates[0] * gates[1]
            all_off = 1.0 - gates.sum().clamp(0.0, 1.0)
            return {
                "kd_losses": kd_losses,
                "utilities": utilities_t.detach(),
                "stable_utilities": utilities_t.detach(),
                "angles": utilities_t.detach(),
                "grad_norms": torch.stack([grad_norms[0], grad_norms[1], grad_norms[2], zero.detach()]),
                "route": route.detach(),
                "teacher_probs": tdist,
                "interaction": zero,
                "sckd_gates": gates.detach(),
                "sckd_both_on": both_on.detach(),
                "sckd_all_off": all_off.detach(),
            }
        if self.routing_mode in {"fixed_local", "local_only"}:
            route = torch.tensor([1.0, 0.0, 0.0], device=logits.device)
            return {
                "kd_losses": kd_losses,
                "utilities": torch.zeros(3, device=logits.device),
                "angles": torch.zeros(3, device=logits.device),
                "grad_norms": torch.zeros(4, device=logits.device),
                "route": route,
                "teacher_probs": tdist,
                "interaction": torch.zeros((), device=logits.device),
            }
        if self.routing_mode in {"fixed_global", "global_only"}:
            route = torch.tensor([0.0, 1.0, 0.0], device=logits.device)
            return {
                "kd_losses": kd_losses,
                "utilities": torch.zeros(3, device=logits.device),
                "angles": torch.zeros(3, device=logits.device),
                "grad_norms": torch.zeros(4, device=logits.device),
                "route": route,
                "teacher_probs": tdist,
                "interaction": torch.zeros((), device=logits.device),
            }
        if self.routing_mode in {"equal", "equal_average", "average"}:
            if self.use_joint_coalition:
                route = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], device=logits.device)
            else:
                route = torch.tensor([0.5, 0.5, 0.0], device=logits.device)
            return {
                "kd_losses": kd_losses,
                "utilities": torch.zeros(3, device=logits.device),
                "angles": torch.zeros(3, device=logits.device),
                "grad_norms": torch.zeros(4, device=logits.device),
                "route": route,
                "teacher_probs": tdist,
                "interaction": torch.zeros((), device=logits.device),
            }
        if not torch.is_grad_enabled() or not self.scur_enabled or self.lambda_coal <= 0:
            if self.use_joint_coalition:
                route = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], device=logits.device)
            else:
                route = torch.tensor([0.5, 0.5, 0.0], device=logits.device)
            return {
                "kd_losses": kd_losses,
                "utilities": torch.zeros(3, device=logits.device),
                "angles": torch.zeros(3, device=logits.device),
                "grad_norms": torch.zeros(4, device=logits.device),
                "route": route,
                "teacher_probs": tdist,
                "interaction": torch.zeros((), device=logits.device),
            }
        proxy_params = self._select_proxy_params(model)
        meta_ce, meta_dice = self._supervised_losses(logits, target)
        meta = meta_ce + meta_dice
        g_meta, _ = _grad_vector(meta, proxy_params, retain_graph=True)
        utilities = []
        angles = []
        grad_norms = [g_meta.norm().detach()]
        for loss in kd_losses:
            g_kd, _ = _grad_vector(loss, proxy_params, retain_graph=True)
            utility, angle = self._utility_from_grads(g_meta, g_kd)
            utilities.append(utility)
            angles.append(angle)
            grad_norms.append(g_kd.norm().detach())
        utilities_t = torch.stack(utilities)
        angles_t = torch.stack(angles)
        grad_norms_t = torch.stack(grad_norms)
        interaction = utilities_t[2] - utilities_t[0] - utilities_t[1]
        if self.use_interaction:
            utilities_for_route = utilities_t.clone()
            utilities_for_route[2] = utilities_for_route[2] + interaction.clamp_min(-2.0).clamp_max(2.0)
        else:
            utilities_for_route = utilities_t
        route = self._route_from_utilities(utilities_for_route)
        return {
            "kd_losses": kd_losses,
            "utilities": utilities_t.detach(),
            "route_utilities": utilities_for_route.detach(),
            "angles": angles_t.detach(),
            "grad_norms": grad_norms_t.detach(),
            "route": route,
            "teacher_probs": tdist,
            "interaction": interaction.detach(),
        }

    def _stable_scur(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Mapping[str, Any],
        model: Optional[nn.Module],
        images: Optional[torch.Tensor],
        teacher_provider: Any,
    ) -> Dict[str, Any]:
        base = self._scur_for_logits(logits, target, teacher_info, model)
        if self.routing_mode in {"sckd_hard_gate", "sckd_hard_gating", "sckd_style_hard_gate", "sckd_style_hard_gating"}:
            base["stable_utilities"] = base["utilities"]
            return base
        if not torch.is_grad_enabled() or not self.scur_enabled or self.num_environments_per_batch <= 1:
            base["stable_utilities"] = base["utilities"]
            return base
        if model is None or images is None or teacher_provider is None:
            base["stable_utilities"] = base["utilities"]
            return base
        envs = _sample_subset(
            self.environment_names,
            self.num_environments_per_batch,
            include_original=self.use_original_environment,
        )
        utilities = [base["utilities"]]
        for env_name in envs:
            if env_name == "original":
                continue
            env_images, inverse = apply_label_preserving_environment(images, env_name)
            env_output = model(env_images)
            env_logits = inverse(extract_logits(env_output))
            env_teacher = teacher_provider.infer(env_images, target_size=tuple(int(v) for v in env_logits.shape[-2:]))
            if env_name in {"horizontal_flip", "vertical_flip"}:
                env_teacher = {key: inverse(value) if isinstance(value, torch.Tensor) and value.dim() == 4 else value for key, value in env_teacher.items()}
            env_state = self._scur_for_logits(env_logits, target, env_teacher, model)
            utilities.append(env_state["utilities"])
        utility_stack = torch.stack(utilities, dim=0)
        if self.robust_mode == "cvar":
            k = max(1, int(math.ceil(float(self.cvar_alpha) * utility_stack.shape[0])))
            stable = torch.sort(utility_stack, dim=0).values[:k].mean(dim=0)
        else:
            stable = utility_stack.mean(dim=0) - self.variance_penalty * utility_stack.var(dim=0, unbiased=False).clamp_min(0.0).sqrt()
        base["stable_utilities"] = stable.detach()
        base["route"] = self._route_from_utilities(stable)
        return base

    def _coalition_loss(self, scur_state: Mapping[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        kd_losses = scur_state["kd_losses"]
        route = scur_state["route"]
        loss = route[0] * kd_losses[0] + route[1] * kd_losses[1] + route[2] * kd_losses[2]
        teacher = (
            route[0] * scur_state["teacher_probs"]["q_local"]
            + route[1] * scur_state["teacher_probs"]["q_global"]
            + route[2] * scur_state["teacher_probs"]["q_joint"]
        )
        teacher = stable_normalize_probs(teacher.detach())
        return loss, teacher

    def _fsa_loss(
        self,
        images: Optional[torch.Tensor],
        image_paths: Optional[Sequence[str]],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.fsa_enabled or images is None:
            dev = images.device if images is not None else self.route_probs_ema.device
            zero = torch.zeros((), device=dev)
            return zero, {"fsa_pair_count": zero, "fsa_relation_error": zero}
        student_feat = self.feature_hook.feature
        if student_feat is None:
            raise RuntimeError("FSA is enabled but no student feature was captured. Check student_feature_layer.")
        with torch.no_grad():
            foundation_feat = self.foundation(images, image_paths=image_paths)
        return self.fsa(student_feat, foundation_feat)

    def _consistency_loss(self, logits: torch.Tensor, images: Optional[torch.Tensor], model: Optional[nn.Module]) -> torch.Tensor:
        if not self.cons_enabled or self.lambda_cons <= 0 or images is None or model is None or not torch.is_grad_enabled():
            return logits.sum() * 0.0
        env_images, inverse = apply_label_preserving_environment(images, self.cons_environment)
        env_logits = inverse(extract_logits(model(env_images)))
        p0 = torch.softmax(logits.detach(), dim=1)
        logp = F.log_softmax(env_logits, dim=1)
        return F.kl_div(logp, p0, reduction="batchmean")

    def _gradient_diag(
        self,
        losses: Mapping[str, torch.Tensor],
        model: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        if (
            not self.gradient_diagnostics
            or not torch.is_grad_enabled()
            or self.global_step % self.gradient_diag_interval != 0
            or model is None
        ):
            dev = next(iter(losses.values())).device
            return {
                "grad_cos_sup_coal": torch.zeros((), device=dev),
                "grad_cos_sup_fsa": torch.zeros((), device=dev),
                "grad_cos_sup_topo": torch.zeros((), device=dev),
                "grad_cos_coal_topo": torch.zeros((), device=dev),
            }
        params = self._select_proxy_params(model)
        vecs: Dict[str, torch.Tensor] = {}
        for key in ("sup", "coal", "fsa", "topo"):
            loss = losses.get(key)
            if loss is None or not loss.requires_grad:
                continue
            vecs[key], _ = _grad_vector(loss, params, retain_graph=True)
        out = {}
        pairs = {
            "grad_cos_sup_coal": ("sup", "coal"),
            "grad_cos_sup_fsa": ("sup", "fsa"),
            "grad_cos_sup_topo": ("sup", "topo"),
            "grad_cos_coal_topo": ("coal", "topo"),
        }
        for name, (a, b) in pairs.items():
            if a in vecs and b in vecs:
                out[name] = _cosine_from_vectors(vecs[a], vecs[b]).detach()
            else:
                dev = next(iter(losses.values())).device
                out[name] = torch.zeros((), device=dev)
        return out

    @torch.no_grad()
    def _accumulate_epoch(self, scur_state: Optional[Mapping[str, Any]], stats: Mapping[str, torch.Tensor]) -> None:
        if scur_state is not None:
            self._epoch_count += 1
            self._sum_utility += scur_state["utilities"].detach().double().cpu()
            self._sum_stable_utility += scur_state.get("stable_utilities", scur_state["utilities"]).detach().double().cpu()
            self._sum_route += scur_state["route"].detach().double().cpu()
            self._sum_grad_norm += scur_state["grad_norms"].detach().double().cpu()
            self._sum_interaction += float(scur_state["interaction"].detach().cpu().item())
            route = scur_state["route"].detach().float().clamp_min(1e-8)
            self._sum_route_entropy += float((-(route * route.log()).sum()).cpu().item())
            if "sckd_gates" in scur_state:
                gates = scur_state["sckd_gates"].detach().double().cpu()
                self._sum_sckd_gate[0] += gates[0]
                self._sum_sckd_gate[1] += gates[1]
                self._sum_sckd_gate[2] += float(scur_state["sckd_both_on"].detach().cpu().item())
                self._sum_sckd_gate[3] += float(scur_state["sckd_all_off"].detach().cpu().item())
                self._sum_sckd_cosine += scur_state["angles"][:2].detach().double().cpu()
        for key, value in stats.items():
            if key.startswith("grad_cos_"):
                self._sum_conflict[key] = self._sum_conflict.get(key, 0.0) + float(value.detach().cpu().item())

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Optional[Mapping[str, Any]] = None,
        model_output: Any = None,
        model: Optional[nn.Module] = None,
        images: Optional[torch.Tensor] = None,
        teacher_provider: Any = None,
        image_paths: Optional[Sequence[str]] = None,
        update_state: bool = False,
        epoch: Optional[int] = None,
        global_step: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        if epoch is not None:
            self.set_epoch(epoch)
        if global_step is not None:
            self.global_step = int(global_step)
        ce, dice = self._supervised_losses(student_logits, target)
        sup = self.lambda_ce * ce + self.lambda_dice * dice

        fsa_raw, fsa_stats = self._fsa_loss(images=images, image_paths=image_paths)
        lambda_fsa = self.fsa.current_weight(self.current_epoch)
        fsa_weighted = lambda_fsa * fsa_raw

        scur_state = None
        coal_raw = student_logits.sum() * 0.0
        routed_teacher = None
        if self.scur_enabled and self.lambda_coal > 0:
            if teacher_info is None:
                raise RuntimeError("SCUR is enabled but teacher_info is missing")
            scur_state = self._stable_scur(
                student_logits,
                target,
                teacher_info,
                model=model,
                images=images,
                teacher_provider=teacher_provider,
            )
            coal_raw, routed_teacher = self._coalition_loss(scur_state)
        coal_weighted = self.lambda_coal * coal_raw

        if routed_teacher is None and teacher_info is not None:
            routed_teacher = self._teacher_distributions(teacher_info, tuple(int(v) for v in student_logits.shape[-2:]))["q_joint"]
        topo_raw, topo_stats = self.pgtd(
            torch.softmax(student_logits, dim=1),
            routed_teacher if routed_teacher is not None else torch.softmax(student_logits.detach(), dim=1),
            target,
            global_step=self.global_step,
        )
        topo_weighted = self.pgtd.loss_weight * topo_raw

        cons_raw = self._consistency_loss(student_logits, images=images, model=model)
        cons_weighted = self.lambda_cons * cons_raw

        total = sup + coal_weighted + fsa_weighted + topo_weighted + cons_weighted
        total = _finite_scalar(total, student_logits.sum())
        diag = self._gradient_diag(
            {"sup": sup, "coal": coal_raw, "fsa": fsa_raw, "topo": topo_raw},
            model=model,
        )
        stats: Dict[str, torch.Tensor] = {
            "total_loss": total,
            "loss_total": total.detach(),
            "loss_sup": sup.detach(),
            "loss_ce": ce.detach(),
            "loss_dice": dice.detach(),
            "loss_coal": coal_raw.detach(),
            "loss_fsa": fsa_raw.detach(),
            "loss_topo": topo_raw.detach(),
            "loss_consistency": cons_raw.detach(),
            "weighted_loss_coal": coal_weighted.detach(),
            "weighted_loss_fsa": fsa_weighted.detach(),
            "weighted_loss_topo": topo_weighted.detach(),
            "weighted_loss_consistency": cons_weighted.detach(),
            "lambda_fsa_current": torch.tensor(lambda_fsa, device=student_logits.device),
            **{k: v.detach() for k, v in fsa_stats.items()},
            **{k: v.detach() for k, v in topo_stats.items()},
            **diag,
        }
        if scur_state is not None:
            route = scur_state["route"].detach()
            util = scur_state["utilities"].detach()
            stable = scur_state.get("stable_utilities", util).detach()
            stats.update(
                {
                    "coalition_route_local": route[0],
                    "coalition_route_global": route[1],
                    "coalition_route_joint": route[2],
                    "coalition_utility_local": util[0],
                    "coalition_utility_global": util[1],
                    "coalition_utility_joint": util[2],
                    "coalition_stable_utility_local": stable[0],
                    "coalition_stable_utility_global": stable[1],
                    "coalition_stable_utility_joint": stable[2],
                    "coalition_interaction_lg": scur_state["interaction"].detach(),
                    "coalition_grad_cos_local": scur_state["angles"][0].detach(),
                    "coalition_grad_cos_global": scur_state["angles"][1].detach(),
                    "coalition_grad_cos_joint": scur_state["angles"][2].detach(),
                    "coalition_route_sum_error": (route.sum() - 1.0).abs(),
                    "coalition_grad_norm_meta": scur_state["grad_norms"][0].detach(),
                    "coalition_grad_norm_local": scur_state["grad_norms"][1].detach(),
                    "coalition_grad_norm_global": scur_state["grad_norms"][2].detach(),
                    "coalition_grad_norm_joint": scur_state["grad_norms"][3].detach(),
                }
            )
            if "sckd_gates" in scur_state:
                gates = scur_state["sckd_gates"].detach()
                stats.update(
                    {
                        "sckd_gate_local": gates[0],
                        "sckd_gate_global": gates[1],
                        "sckd_both_on_rate": scur_state["sckd_both_on"].detach(),
                        "sckd_all_off_rejection_rate": scur_state["sckd_all_off"].detach(),
                        "sckd_cos_local": scur_state["angles"][0].detach(),
                        "sckd_cos_global": scur_state["angles"][1].detach(),
                    }
                )
        if update_state:
            self._accumulate_epoch(scur_state, stats)
            self.global_step += 1
        return stats

    @torch.no_grad()
    def on_epoch_end(self, epoch: int, output_dir: str | Path, class_names: Optional[Sequence[str]] = None) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        denom = max(int(self._epoch_count), 1)
        path = out / f"v4_costa_coalition_epoch_{int(epoch):03d}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["coalition", "mean_utility", "mean_stable_utility", "mean_route_probability", "mean_grad_norm"])
            for idx, name in enumerate(COALITION_NAMES):
                writer.writerow(
                    [
                        name,
                        f"{float(self._sum_utility[idx].item()) / denom:.8f}",
                        f"{float(self._sum_stable_utility[idx].item()) / denom:.8f}",
                        f"{float(self._sum_route[idx].item()) / denom:.8f}",
                        f"{float(self._sum_grad_norm[idx + 1].item()) / denom:.8f}",
                    ]
                )
        report = {
            "epoch": int(epoch),
            "stage": self.stage,
            "num_updates": int(self._epoch_count),
            "mean_interaction_lg": float(self._sum_interaction) / denom,
            "mean_route_entropy": float(self._sum_route_entropy) / denom,
            "mean_meta_grad_norm": float(self._sum_grad_norm[0].item()) / denom,
            "module_enabled": {
                "fsa": bool(self.fsa_enabled and self.fsa.loss_weight > 0),
                "scur": bool(self.scur_enabled and self.lambda_coal > 0),
                "pgtd": bool(self.pgtd.enabled and self.pgtd.loss_weight > 0),
                "robust_consistency": bool(self.cons_enabled and self.lambda_cons > 0),
            },
            "gradient_diagnostics": {
                key: float(value) / denom for key, value in sorted(self._sum_conflict.items())
            },
            "sckd_style_hard_gradient_gating": {
                "note": "SCKD-style hard gradient gating baseline; not a complete SCKD reproduction.",
                "local_gate_activation_rate": float(self._sum_sckd_gate[0].item()) / denom,
                "global_gate_activation_rate": float(self._sum_sckd_gate[1].item()) / denom,
                "both_on_rate": float(self._sum_sckd_gate[2].item()) / denom,
                "all_off_rejection_rate": float(self._sum_sckd_gate[3].item()) / denom,
                "mean_local_gradient_cosine": float(self._sum_sckd_cosine[0].item()) / denom,
                "mean_global_gradient_cosine": float(self._sum_sckd_cosine[1].item()) / denom,
            },
        }
        with open(out / f"v4_costa_epoch_{int(epoch):03d}.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        self._reset_epoch_accumulators()


def apply_costa_stage_trainability(model: nn.Module, costa_cfg: Mapping[str, Any]) -> None:
    stage = str(costa_cfg.get("stage", "B")).upper()
    if stage == "A" and bool(costa_cfg.get("freeze_decoder", False)):
        for name, param in model.named_parameters():
            lname = name.lower()
            if any(token in lname for token in ("decoder", "classifier", "segmentation_head", "head")):
                param.requires_grad_(False)
        print("[COSTA-KD] Stage A freeze_decoder=true; decoder/head parameters frozen.")
    freeze_encoder_blocks = int(costa_cfg.get("freeze_encoder_blocks", 0))
    if stage == "B" and freeze_encoder_blocks > 0:
        frozen = 0
        for name, param in model.named_parameters():
            lname = name.lower()
            if ("backbone" in lname or "encoder" in lname) and frozen < freeze_encoder_blocks:
                param.requires_grad_(False)
                frozen += 1
        print(f"[COSTA-KD] Stage B froze encoder proxy parameters: {frozen}")


def build_costa_param_groups(
    model: nn.Module,
    criterion: nn.Module,
    base_lr: float,
    weight_decay: float,
    costa_cfg: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    encoder_mult = float(costa_cfg.get("encoder_lr_multiplier", 1.0))
    projection_mult = float(costa_cfg.get("projection_lr_multiplier", 1.0))
    encoder_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    seen = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        lname = name.lower()
        if "backbone" in lname or "encoder" in lname:
            encoder_params.append(param)
        else:
            other_params.append(param)
    criterion_params = [p for p in criterion.parameters() if p.requires_grad and id(p) not in seen]
    groups: List[Dict[str, Any]] = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": float(base_lr) * encoder_mult, "weight_decay": float(weight_decay)})
    if other_params:
        groups.append({"params": other_params, "lr": float(base_lr), "weight_decay": float(weight_decay)})
    if criterion_params:
        groups.append({"params": criterion_params, "lr": float(base_lr) * projection_mult, "weight_decay": float(weight_decay)})
    return groups
