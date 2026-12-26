import json
from pathlib import Path
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.rchd import soften_probs, stable_normalize_probs
from src.utils.pathing import resolve_project_path


class MultiClassDiceLoss(nn.Module):
    """
    多分类 Dice Loss，支持 ignore_index。
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        eps: float = 1e-6,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.eps = float(eps)
        if class_weights is not None:
            if len(class_weights) != self.num_classes:
                raise ValueError(
                    "class_weights length must equal num_classes "
                    f"({len(class_weights)} vs {self.num_classes})"
                )
            cw = torch.tensor(class_weights, dtype=torch.float32)
            cw = cw / cw.sum().clamp_min(1e-12)
            self.register_buffer("class_weights", cw)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B, C, H, W], target: [B, H, W]
        probs = torch.softmax(logits, dim=1)
        target = target.long()

        valid_mask = (target != self.ignore_index).unsqueeze(1)  # [B,1,H,W]
        target_clamped = target.clone()
        target_clamped[target_clamped == self.ignore_index] = 0
        target_onehot = torch.nn.functional.one_hot(
            target_clamped, num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        probs = probs * valid_mask
        target_onehot = target_onehot * valid_mask

        intersection = torch.sum(probs * target_onehot, dim=(0, 2, 3))
        union = torch.sum(probs, dim=(0, 2, 3)) + torch.sum(
            target_onehot, dim=(0, 2, 3)
        )
        dice = (2.0 * intersection + self.eps) / (union + self.eps)
        dice_loss = 1.0 - dice
        if self.class_weights is not None:
            return torch.sum(dice_loss * self.class_weights)
        return dice_loss.mean()


class JointLoss(nn.Module):
    """
    联合损失：
      Loss = CrossEntropyLoss + DiceLoss
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = int(ignore_index)
        ce_tensor = None
        if class_weights is not None:
            if len(class_weights) != int(num_classes):
                raise ValueError(
                    "class_weights length must equal num_classes "
                    f"({len(class_weights)} vs {num_classes})"
                )
            ce_tensor = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", ce_tensor)
        else:
            self.class_weights = None
        self.dice = MultiClassDiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_weights=class_weights,
        )

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_weight = None
        if self.class_weights is not None:
            ce_weight = self.class_weights.to(logits.device)
        ce_loss = F.cross_entropy(
            logits,
            target,
            weight=ce_weight,
            ignore_index=self.ignore_index,
        )
        dice_loss = self.dice(logits, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class OHEMCELoss(nn.Module):
    """
    OHEM Cross Entropy:
    - 仅对困难像素（高损失）回传梯度
    - 支持 keep_ratio 或阈值筛选
    """

    def __init__(
        self,
        ignore_index: int = 255,
        keep_ratio: float = 0.7,
        thresh: Optional[float] = None,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.keep_ratio = float(keep_ratio)
        self.thresh = float(thresh) if thresh is not None else None
        if class_weights is not None:
            cw = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", cw)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weight = None
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)

        per_pixel_loss = F.cross_entropy(
            logits,
            target,
            weight=weight,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        valid_mask = target != self.ignore_index
        valid_losses = per_pixel_loss[valid_mask]
        if valid_losses.numel() == 0:
            return per_pixel_loss.mean() * 0.0

        min_kept = max(1, int(valid_losses.numel() * self.keep_ratio))
        if self.thresh is not None:
            hard_losses = valid_losses[valid_losses >= self.thresh]
            if hard_losses.numel() >= min_kept:
                return hard_losses.mean()

        topk_losses, _ = torch.topk(valid_losses, k=min_kept, largest=True, sorted=False)
        return topk_losses.mean()


class BoundaryAuxLoss(nn.Module):
    """
    总损失：
      Total = MainLoss + boundary_weight * BoundaryBCE
    边界 GT 使用形态学梯度动态生成。
    """

    requires_model_output = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        boundary_weight: float = 0.1,
        main_loss_name: str = "ce",
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.boundary_weight = float(boundary_weight)
        self.main_loss_name = str(main_loss_name).lower()
        if self.main_loss_name == "joint":
            self.main_loss = JointLoss(
                num_classes=num_classes,
                ignore_index=ignore_index,
                ce_weight=float(ce_weight),
                dice_weight=float(dice_weight),
            )
        else:
            self.main_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def _build_boundary_target(self, target: torch.Tensor) -> torch.Tensor:
        # target: [B,H,W]
        valid = (target != self.ignore_index).unsqueeze(1)  # [B,1,H,W]
        tgt = target.clone()
        tgt[~(target != self.ignore_index)] = 0
        tgt = tgt.float().unsqueeze(1)
        # 形态学梯度：dilation - erosion
        dil = F.max_pool2d(tgt, kernel_size=3, stride=1, padding=1)
        ero = -F.max_pool2d(-tgt, kernel_size=3, stride=1, padding=1)
        grad = (dil - ero).abs()
        boundary = (grad > 0).float()
        boundary = boundary * valid.float()
        return boundary, valid.float()

    def forward(self, model_output, target: torch.Tensor) -> torch.Tensor:
        if isinstance(model_output, dict):
            logits = model_output.get("out")
            bnd_logits = model_output.get("aux_boundary")
        else:
            logits = model_output
            bnd_logits = None

        if bnd_logits is None and self.boundary_weight != 0:
            raise ValueError(
                "BoundaryAuxLoss requires 'aux_boundary' logits. Enable use_boundary_aux on the model."
            )
        main = self.main_loss(logits, target)
        if self.boundary_weight == 0:
            return main

        bnd_target, valid_mask = self._build_boundary_target(target)
        bce_map = F.binary_cross_entropy_with_logits(
            bnd_logits, bnd_target, reduction="none"
        )
        denom = valid_mask.sum().clamp_min(1.0)
        bce = (bce_map * valid_mask).sum() / denom
        return main + self.boundary_weight * bce


class KD_CE_Loss(nn.Module):
    """
    集成蒸馏损失：
      Loss = ce_weight * CE(student, gt) + kd_weight * KL(student_T || teacher_T)
    """

    requires_teacher_probs = True

    def __init__(
        self,
        ignore_index: int = 255,
        ce_weight: float = 1.0,
        kd_weight: float = 0.3,
        temperature: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
    ):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.ce_weight = float(ce_weight)
        self.kd_weight = float(kd_weight)
        self.temperature = float(temperature)
        if class_weights is not None:
            cw = torch.tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", cw)
        else:
            self.class_weights = None

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_soft_probs: torch.Tensor,
    ) -> torch.Tensor:
        ce_w = None
        if self.class_weights is not None:
            ce_w = self.class_weights.to(student_logits.device)
        ce = F.cross_entropy(
            student_logits,
            target,
            weight=ce_w,
            ignore_index=self.ignore_index,
        )

        t = self.temperature
        s_logp = F.log_softmax(student_logits / t, dim=1)
        # teacher_soft_probs 已是概率，按温度再平滑一次可提升稳定性
        tea = teacher_soft_probs.clamp_min(1e-8)
        tea = tea / tea.sum(dim=1, keepdim=True).clamp_min(1e-8)

        kl_map = F.kl_div(s_logp, tea, reduction="none").sum(dim=1)  # [B,H,W]
        valid = (target != self.ignore_index).float()
        denom = valid.sum().clamp_min(1.0)
        kd = (kl_map * valid).sum() / denom
        kd = kd * (t * t)

        return self.ce_weight * ce + self.kd_weight * kd


class RCHDLoss(nn.Module):
    """
    Reliability- and Confusion-aware Heterogeneous Distillation loss.

    Total = lambda_ce * CE + lambda_dice * Dice + lambda_rkd * RKD + lambda_crd * CRD
    KL direction is teacher target q^T to student log-probability p_s^T.
    """

    requires_rchd_teacher = True

    def __init__(
        self,
        num_classes: int,
        ignore_index: int = 255,
        lambda_ce: float = 1.0,
        lambda_dice: float = 1.0,
        lambda_rkd: float = 1.0,
        lambda_crd: float = 0.1,
        distillation_temperature: float = 4.0,
        class_weights: Optional[Sequence[float]] = None,
        confusion_path: str = "",
        use_crd: bool = True,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.lambda_ce = float(lambda_ce)
        self.lambda_dice = float(lambda_dice)
        self.lambda_rkd = float(lambda_rkd)
        self.lambda_crd = float(lambda_crd)
        self.temperature = float(distillation_temperature)
        self.use_crd = bool(use_crd) and self.lambda_crd > 0.0
        self.eps = float(eps)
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
        adjacency = self._load_confusion_adjacency(confusion_path)
        self.register_buffer("confusion_adjacency", adjacency)

    def _load_confusion_adjacency(self, confusion_path: str) -> torch.Tensor:
        adjacency = torch.zeros((self.num_classes, self.num_classes), dtype=torch.float32)
        if not confusion_path:
            return adjacency
        path = resolve_project_path(confusion_path)
        if not path.exists():
            return adjacency
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        matrix = payload.get("confusion_adjacency") or payload.get("adjacency")
        if matrix is not None:
            mat = torch.tensor(matrix, dtype=torch.float32)
            if mat.shape == adjacency.shape:
                adjacency = mat
        relations = payload.get("topk_relations") or payload.get("relations")
        if isinstance(relations, dict):
            adjacency.zero_()
            for raw_c, items in relations.items():
                c = int(raw_c)
                if c < 0 or c >= self.num_classes:
                    continue
                for item in items:
                    if isinstance(item, dict):
                        k = int(item.get("class_id", item.get("class", -1)))
                        w = float(item.get("weight", item.get("score", 0.0)))
                    else:
                        k = int(item[0])
                        w = float(item[1])
                    if 0 <= k < self.num_classes and k != c:
                        adjacency[c, k] = max(float(w), 0.0)
        adjacency.fill_diagonal_(0.0)
        return torch.nan_to_num(adjacency, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)

    def _safe_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return logits.sum() * 0.0
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        return F.cross_entropy(logits, target, weight=weight, ignore_index=self.ignore_index)

    def _rkd_loss(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        fused_probs: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        valid = (target != self.ignore_index).float()
        if valid.sum() == 0:
            return student_logits.sum() * 0.0
        t = max(float(self.temperature), self.eps)
        teacher_t = soften_probs(fused_probs, temperature=t, eps=self.eps)
        student_logp = F.log_softmax(student_logits / t, dim=1)
        kl_map = F.kl_div(student_logp, teacher_t, reduction="none").sum(dim=1)
        weights = gate.to(student_logits.device).float() * valid
        denom = weights.sum().clamp_min(self.eps)
        return (kl_map * weights).sum() / denom * (t * t)

    def _crd_loss(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        fused_probs: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        if not self.use_crd or self.confusion_adjacency.sum() <= 0:
            return student_logits.sum() * 0.0
        valid = target != self.ignore_index
        if valid.sum() == 0:
            return student_logits.sum() * 0.0
        q = stable_normalize_probs(fused_probs, eps=self.eps)
        z = student_logits
        t = max(float(self.temperature), self.eps)
        gate = gate.to(z.device).float()
        adjacency = self.confusion_adjacency.to(z.device)
        total = z.sum() * 0.0
        for c in range(self.num_classes):
            class_mask = (target == c) & valid
            if class_mask.sum() == 0:
                continue
            confusing = torch.nonzero(adjacency[c] > 0, as_tuple=False).view(-1)
            for k_tensor in confusing:
                k = int(k_tensor.item())
                rel_weight = adjacency[c, k]
                teacher_rel = torch.log(q[:, c].clamp_min(self.eps) / q[:, k].clamp_min(self.eps))
                student_rel = (z[:, c] - z[:, k]) / t
                rel_loss = F.smooth_l1_loss(student_rel, teacher_rel, reduction="none")
                total = total + (rel_loss * gate * class_mask.float() * rel_weight).sum()
        denom = (gate * valid.float()).sum().clamp_min(self.eps)
        return total / denom

    def forward(
        self,
        student_logits: torch.Tensor,
        target: torch.Tensor,
        teacher_info: dict,
    ) -> dict:
        fused_probs = teacher_info["fused_probs"].detach()
        gate = teacher_info.get("gate")
        if gate is None:
            gate = torch.ones_like(target, dtype=torch.float32, device=student_logits.device)
        else:
            gate = gate.detach().to(student_logits.device)

        ce = self._safe_ce(student_logits, target)
        dice = self.dice(student_logits, target)
        rkd = self._rkd_loss(student_logits, target, fused_probs, gate)
        crd = self._crd_loss(student_logits, target, fused_probs, gate)
        total = self.lambda_ce * ce + self.lambda_dice * dice + self.lambda_rkd * rkd + self.lambda_crd * crd
        return {
            "total_loss": total,
            "weighted_ce_loss": ce.detach(),
            "dice_loss": dice.detach(),
            "rkd_loss": rkd.detach(),
            "crd_loss": crd.detach(),
            "mean_teacher_disagreement": teacher_info.get("mean_teacher_disagreement", torch.tensor(0.0, device=student_logits.device)).detach(),
            "mean_distillation_gate": teacher_info.get("mean_distillation_gate", torch.tensor(1.0, device=student_logits.device)).detach(),
        }
