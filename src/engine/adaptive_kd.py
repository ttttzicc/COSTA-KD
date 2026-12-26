from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.losses import MultiClassDiceLoss
from src.engine.rchd import stable_normalize_probs
from src.engine.rchd_v2 import resize_logits
from src.utils.pathing import resolve_project_path


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    resolved = resolve_project_path(path)
    h = hashlib.sha256()
    with open(resolved, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _zero_like_loss(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def _masked_mean(value: torch.Tensor, mask: torch.Tensor, default: float = 0.0) -> torch.Tensor:
    weights = mask.float()
    denom = weights.sum()
    if float(denom.detach().item()) <= 0.0:
        return value.sum() * 0.0 + float(default)
    return (value.float() * weights).sum() / denom.clamp_min(1.0)


def _safe_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    class_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    valid = target != int(ignore_index)
    if int(valid.sum().detach().item()) == 0:
        return _zero_like_loss(logits)
    weight = class_weights.to(logits.device) if class_weights is not None else None
    return F.cross_entropy(logits, target.long(), weight=weight, ignore_index=int(ignore_index))

def _teacher_logits(teacher_info: Mapping[str, Any], key: str, size: Tuple[int, int]) -> torch.Tensor:
    source = teacher_info.get("logits", teacher_info)
    if key not in source:
        raise KeyError(f"adaptive KD teacher_info missing key: {key}")
    return resize_logits(source[key], size).float().detach()


def _teacher_probs_from_logits(logits: torch.Tensor, temperature: float, eps: float = 1e-8) -> torch.Tensor:
    t = max(float(temperature), eps)
    probs = torch.softmax(logits.float() / t, dim=1)
    return stable_normalize_probs(probs, eps=eps).detach()


def _kl_map(student_logits: torch.Tensor, teacher_probs: torch.Tensor, temperature: float) -> torch.Tensor:
    t = max(float(temperature), 1e-8)
    logp = F.log_softmax(student_logits / t, dim=1)
    return F.kl_div(logp, teacher_probs.detach(), reduction="none").sum(dim=1) * (t * t)


def _masked_kl_loss(
    student_logits: torch.Tensor,
    target: torch.Tensor,
    teacher_probs: torch.Tensor,
    temperature: float,
    ignore_index: int,
) -> torch.Tensor:
    valid = target != int(ignore_index)
    if int(valid.sum().detach().item()) == 0:
        return _zero_like_loss(student_logits)
    return _masked_mean(_kl_map(student_logits, teacher_probs, temperature), valid)


def _grad_vector(
    loss: torch.Tensor,
    params: Sequence[nn.Parameter],
    retain_graph: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not params or not loss.requires_grad:
        return torch.zeros(1, device=loss.device, dtype=torch.float32), loss.new_tensor(0.0)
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
        return torch.zeros(1, device=loss.device, dtype=torch.float32), used
    return torch.cat(flat, dim=0), used


def _cosine_from_vectors(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    denom = a.norm() * b.norm()
    if float(denom.detach().item()) <= eps:
        return a.new_tensor(0.0)
    return torch.nan_to_num(torch.dot(a, b) / denom.clamp_min(eps), nan=0.0, posinf=0.0, neginf=0.0)


def _select_proxy_params(
    model: Optional[nn.Module],
    selector: str,
    max_tensors: int,
) -> List[nn.Parameter]:
    if model is None:
        return []
    selectors = [v.strip().lower() for v in str(selector or "").split(",") if v.strip()]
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
        if len(selected) >= int(max_tensors):
            return selected
    if selected:
        return selected
    for _name, param in reversed(named):
        if param.requires_grad and id(param) not in seen:
            selected.append(param)
            seen.add(id(param))
        if len(selected) >= int(max_tensors):
            break
    return selected


def _teacher_distributions(
    teacher_info: Mapping[str, Any],
    size: Tuple[int, int],
    temperature: float,
) -> Dict[str, torch.Tensor]:
    z_local = _teacher_logits(teacher_info, "local_original", size)
    z_global = _teacher_logits(teacher_info, "global_original", size)
    return {
        "local_logits": z_local,
        "global_logits": z_global,
        "q_local": _teacher_probs_from_logits(z_local, temperature),
        "q_global": _teacher_probs_from_logits(z_global, temperature),
    }


def _analytic_two_teacher_qp(gram: torch.Tensor, upper: float) -> torch.Tensor:
    g = gram.detach().double().cpu()
    lo = max(0.0, 1.0 - float(upper))
    hi = min(float(upper), 1.0)
    denom = float(g[0, 0] - 2.0 * g[0, 1] + g[1, 1])
    if abs(denom) <= 1e-12:
        a = 0.5
    else:
        a = float((g[1, 1] - g[0, 1]) / denom)
    a = min(max(a, lo), hi)
    return torch.tensor([a, 1.0 - a], dtype=torch.float32, device=gram.device)


def _solve_box_simplex_qp(gram: torch.Tensor, upper: float) -> torch.Tensor:
    m = int(gram.shape[0])
    upper = float(max(upper, 1.0 / max(m, 1)))
    if m == 1:
        return torch.ones(1, device=gram.device, dtype=torch.float32)
    if m == 2:
        return _analytic_two_teacher_qp(gram, upper)

    try:
        import numpy as np
        from scipy.optimize import minimize

        g_np = gram.detach().double().cpu().numpy()
        x0 = np.full(m, 1.0 / m, dtype=np.float64)
        bounds = [(0.0, upper) for _ in range(m)]
        constraints = [{"type": "eq", "fun": lambda x: float(np.sum(x) - 1.0), "jac": lambda x: np.ones_like(x)}]

        def obj(x):
            return 0.5 * float(x @ g_np @ x)

        def jac(x):
            return g_np @ x

        res = minimize(obj, x0, jac=jac, bounds=bounds, constraints=constraints, method="SLSQP", options={"ftol": 1e-12, "maxiter": 200})
        if res.success and np.isfinite(res.x).all():
            alpha = torch.tensor(res.x, device=gram.device, dtype=torch.float32).clamp(0.0, upper)
            return alpha / alpha.sum().clamp_min(1e-8)
    except Exception:
        pass

    alpha = torch.full((m,), 1.0 / m, device=gram.device, dtype=torch.float32)
    return alpha.clamp(0.0, upper) / alpha.sum().clamp_min(1e-8)


def aekd_gradient_weights(
    grads: torch.Tensor,
    tolerance_c: float,
    normalize_gradients: bool = True,
) -> torch.Tensor:
    """AE-KD dual weights for gradients shaped [teacher, batch, ...]."""

    if grads.dim() < 3:
        raise ValueError(f"expected grads with shape [M,B,...], got {tuple(grads.shape)}")
    m = int(grads.shape[0])
    c = float(tolerance_c)
    c = min(max(c, 1.0 / max(m, 1)), 1.0)
    vec = grads.detach().float().reshape(m, int(grads.shape[1]), -1).mean(dim=1)
    norms = vec.norm(dim=1).clamp_min(1e-12)
    if float(norms.max().detach().item()) <= 1e-10:
        return torch.full((m,), 1.0 / m, device=grads.device, dtype=torch.float32)
    gram_vec = vec / norms.view(-1, 1) if normalize_gradients else vec
    gram = gram_vec @ gram_vec.t()

    weights = None
    try:
        from sklearn.svm import OneClassSVM

        nu = 1.0 / (c * float(m))
        gram_np = gram.detach().cpu().numpy()
        svm = OneClassSVM(kernel="precomputed", nu=nu, tol=1e-6)
        svm.fit(gram_np)
        ret = torch.zeros(m, device=grads.device, dtype=torch.float32)
        support = torch.tensor(svm.support_, device=grads.device, dtype=torch.long)
        coef = torch.tensor(svm.dual_coef_.reshape(-1), device=grads.device, dtype=torch.float32)
        ret[support] = coef / float(m * nu)
        weights = ret
    except Exception:
        weights = _solve_box_simplex_qp(gram, upper=c)

    weights = torch.nan_to_num(weights.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    if normalize_gradients:
        weights = weights / norms
    if float(weights.sum().detach().item()) <= 1e-12:
        return torch.full((m,), 1.0 / m, device=grads.device, dtype=torch.float32)
    return weights / weights.sum().clamp_min(1e-8)


class _BaseAdaptiveSegKDLoss(nn.Module):
    requires_costa_kd = True
    deployment_student_only = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        lambda_ce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_kd: float = 1.0,
        temperature: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.lambda_ce = float(lambda_ce)
        self.lambda_dice = float(lambda_dice)
        self.lambda_kd = float(lambda_kd)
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

    def _supervised_losses(self, logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ce = _safe_ce(logits, target, self.ignore_index, self.class_weights)
        dice = self.dice(logits, target)
        sup = self.lambda_ce * ce + self.lambda_dice * dice
        return ce, dice, sup

    def _teacher_state(self, teacher_info: Optional[Mapping[str, Any]], logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        if teacher_info is None:
            raise RuntimeError(f"{self.__class__.__name__} requires teacher_info")
        return _teacher_distributions(teacher_info, tuple(int(v) for v in logits.shape[-2:]), self.temperature)

    def _kd_losses(self, logits: torch.Tensor, target: torch.Tensor, tdist: Mapping[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            _masked_kl_loss(logits, target, tdist["q_local"], self.temperature, self.ignore_index),
            _masked_kl_loss(logits, target, tdist["q_global"], self.temperature, self.ignore_index),
        )

    @staticmethod
    def _stats_common(
        total: torch.Tensor,
        ce: torch.Tensor,
        dice: torch.Tensor,
        sup: torch.Tensor,
        kd_local: torch.Tensor,
        kd_global: torch.Tensor,
        kd_weighted: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return {
            "total_loss": total,
            "loss_total": total.detach(),
            "loss_sup": sup.detach(),
            "loss_ce": ce.detach(),
            "loss_dice": dice.detach(),
            "loss_kd_local": kd_local.detach(),
            "loss_kd_global": kd_global.detach(),
            "loss_kd": kd_weighted.detach(),
            "weighted_loss_kd": kd_weighted.detach(),
        }


class AEKDLoss(_BaseAdaptiveSegKDLoss):
    """AE-KD output distillation adapted to dense segmentation logits."""

    method_name = "AE-KD"

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        lambda_ce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_kd: float = 0.9,
        temperature: float = 4.0,
        tolerance_c: float = 0.6,
        normalize_gradients: bool = True,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            ignore_index=ignore_index,
            lambda_ce=lambda_ce,
            lambda_dice=lambda_dice,
            lambda_kd=lambda_kd,
            temperature=temperature,
            class_weights=class_weights,
        )
        self.tolerance_c = float(tolerance_c)
        self.normalize_gradients = bool(normalize_gradients)

    def _weights_from_losses(self, logits: torch.Tensor, kd_losses: Sequence[torch.Tensor]) -> torch.Tensor:
        if not torch.is_grad_enabled() or not logits.requires_grad:
            return torch.full((len(kd_losses),), 1.0 / len(kd_losses), device=logits.device)
        grads: List[torch.Tensor] = []
        for loss in kd_losses:
            grad = torch.autograd.grad(
                loss,
                logits,
                retain_graph=True,
                create_graph=False,
                allow_unused=True,
            )[0]
            if grad is None:
                grad = torch.zeros_like(logits)
            grads.append(torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0))
        return aekd_gradient_weights(
            torch.stack(grads, dim=0),
            tolerance_c=self.tolerance_c,
            normalize_gradients=self.normalize_gradients,
        ).to(device=logits.device, dtype=logits.dtype)

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Optional[Mapping[str, Any]] = None,
        **_: Any,
    ) -> Dict[str, torch.Tensor]:
        ce, dice, sup = self._supervised_losses(student_logits, target)
        tdist = self._teacher_state(teacher_info, student_logits)
        kd_local, kd_global = self._kd_losses(student_logits, target, tdist)
        weights = self._weights_from_losses(student_logits, (kd_local, kd_global)).detach()
        kd_weighted_raw = weights[0] * kd_local + weights[1] * kd_global
        kd_weighted = self.lambda_kd * kd_weighted_raw
        total = sup + kd_weighted
        stats = self._stats_common(total, ce, dice, sup, kd_local, kd_global, kd_weighted)
        stats.update(
            {
                "aekd_weight_local": weights[0].detach(),
                "aekd_weight_global": weights[1].detach(),
                "aekd_weight_sum_error": (weights.sum() - 1.0).abs().detach(),
                "aekd_tolerance_c": student_logits.new_tensor(self.tolerance_c),
                "aekd_lambda_kd": student_logits.new_tensor(self.lambda_kd),
            }
        )
        return stats


class SCKDStrictLoss(_BaseAdaptiveSegKDLoss):
    """Strict SCKD binary gradient gates over a list of output KD losses."""

    method_name = "SCKD strict"

    def __init__(
        self,
        num_classes: int,
        ignore_index: int,
        lambda_ce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_kd: float = 0.9,
        temperature: float = 1.0,
        cosine_threshold: float = 0.0,
        normalize_active_gates: bool = False,
        use_all_parameters: bool = True,
        proxy_parameter_selector: str = "classifier,segmentation_head,head",
        max_proxy_tensors: int = 8,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            ignore_index=ignore_index,
            lambda_ce=lambda_ce,
            lambda_dice=lambda_dice,
            lambda_kd=lambda_kd,
            temperature=temperature,
            class_weights=class_weights,
        )
        self.cosine_threshold = float(cosine_threshold)
        self.normalize_active_gates = bool(normalize_active_gates)
        self.use_all_parameters = bool(use_all_parameters)
        self.proxy_parameter_selector = str(proxy_parameter_selector)
        self.max_proxy_tensors = int(max_proxy_tensors)

    def _routes(
        self,
        sup: torch.Tensor,
        kd_losses: Sequence[torch.Tensor],
        model: Optional[nn.Module],
        logits: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not torch.is_grad_enabled():
            gates = torch.zeros(2, device=logits.device, dtype=logits.dtype)
            route = torch.zeros(2, device=logits.device, dtype=logits.dtype)
            return gates, route, torch.zeros(2, device=logits.device, dtype=logits.dtype)
        if self.use_all_parameters and model is not None:
            params = [param for param in model.parameters() if param.requires_grad]
        else:
            params = _select_proxy_params(model, self.proxy_parameter_selector, self.max_proxy_tensors)
        if not params:
            params = []
        g_sup, _ = _grad_vector(sup, params, retain_graph=True)
        cosines: List[torch.Tensor] = []
        for loss in kd_losses:
            g_kd, _ = _grad_vector(loss, params, retain_graph=True)
            cosines.append(_cosine_from_vectors(g_sup, g_kd))
        cos = torch.stack(cosines) if cosines else torch.zeros(2, device=logits.device)
        gates = (cos > self.cosine_threshold).to(dtype=logits.dtype)
        if self.normalize_active_gates:
            route = gates / gates.sum().clamp_min(1.0)
        else:
            route = gates
        return gates.detach(), route.detach(), torch.nan_to_num(cos.detach(), nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: Optional[Mapping[str, Any]] = None,
        model: Optional[nn.Module] = None,
        **_: Any,
    ) -> Dict[str, torch.Tensor]:
        ce, dice, sup = self._supervised_losses(student_logits, target)
        tdist = self._teacher_state(teacher_info, student_logits)
        kd_local, kd_global = self._kd_losses(student_logits, target, tdist)
        gates, route, cos = self._routes(sup, (kd_local, kd_global), model=model, logits=student_logits)
        kd_weighted_raw = route[0] * kd_local + route[1] * kd_global
        kd_weighted = self.lambda_kd * kd_weighted_raw
        total = sup + kd_weighted
        stats = self._stats_common(total, ce, dice, sup, kd_local, kd_global, kd_weighted)
        stats.update(
            {
                "sckd_gate_local": gates[0],
                "sckd_gate_global": gates[1],
                "sckd_route_local": route[0],
                "sckd_route_global": route[1],
                "sckd_route_sum_error": torch.where(
                    gates.sum() > 0,
                    (route.sum() - 1.0).abs(),
                    route.sum().abs(),
                ).detach(),
                "sckd_active_count": gates.sum().detach(),
                "sckd_cos_local": cos[0],
                "sckd_cos_global": cos[1],
                "sckd_both_on_rate": (gates[0] * gates[1]).detach(),
                "sckd_all_off_rejection_rate": (1.0 - gates.sum().clamp(0.0, 1.0)).detach(),
                "sckd_cosine_threshold": student_logits.new_tensor(self.cosine_threshold),
            }
        )
        return stats
