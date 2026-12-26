"""Appearance controls and coefficient-screen perturbations."""
import torch
import torch.nn.functional as F
from .costa_kd import (COSTAKDLoss, _sample_subset, extract_logits,
                       apply_label_preserving_environment)


class MatchedAppearanceLoss(COSTAKDLoss):
    """0.5 * Lsup(original) + 0.5 * Lsup(one sampled appearance view).

    This is an explicitly stronger augmentation-only control, not a distillation
    method. Perturbations are applied AFTER normalization, to the whole batch,
    using precisely the existing COSTA helper. Validation uses the clean view.
    """
    def forward(self, student_logits, target, model=None, images=None, **kwargs):
        stats = super().forward(student_logits, target, model=model, images=images, **kwargs)
        if model is None or not model.training or not torch.is_grad_enabled():
            return stats
        if images is None:
            raise ValueError("Matched appearance control needs original normalized inputs")
        selected = _sample_subset(["original", "brightness", "blur"], 2, include_original=True)
        name = next(x for x in selected if x != "original")
        changed, _ = apply_label_preserving_environment(images, name)
        extra_logits = extract_logits(model(changed))
        ce, dice = self._supervised_losses(extra_logits, target)
        original = stats["total_loss"]
        extra = self.lambda_ce * ce + self.lambda_dice * dice
        total = 0.5 * (original + extra)
        stats.update(total_loss=total, loss_total=total.detach(), loss_sup=total.detach(),
                     loss_ce=0.5 * (stats["loss_ce"] + ce.detach()),
                     loss_dice=0.5 * (stats["loss_dice"] + dice.detach()),
                     matched_original_sup=original.detach(), matched_changed_sup=extra.detach(),
                     matched_brightness=total.new_tensor(float(name == "brightness")),
                     matched_blur=total.new_tensor(float(name == "blur")))
        return stats


def change_appearance(images, name, brightness=0.08, kernel=3):
    if name == "original":
        return images
    if name == "brightness":
        return images + float(brightness)
    if name == "blur":
        kernel = int(kernel)
        if kernel < 1 or kernel % 2 != 1:
            raise ValueError("Blur kernel must be a positive odd integer")
        return F.avg_pool2d(images, kernel, stride=1, padding=kernel // 2)
    raise ValueError("Unexpected appearance condition: " + name)


class ConfigurableCOSTA(COSTAKDLoss):
    def __init__(self, *args, perturbation=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.perturbation = perturbation or {"brightness_shift": 0.08, "blur_kernel": 3}

    def _stable_scur(self, logits, target, teacher_info, model, images, teacher_provider):
        base = self._scur_for_logits(logits, target, teacher_info, model)
        if not torch.is_grad_enabled() or self.num_environments_per_batch <= 1:
            base["stable_utilities"] = base["utilities"]
            return base
        envs = _sample_subset(self.environment_names, self.num_environments_per_batch,
                              include_original=self.use_original_environment)
        utilities = [base["utilities"]]
        for name in envs:
            if name == "original":
                continue
            changed = change_appearance(images, name, self.perturbation["brightness_shift"], self.perturbation["blur_kernel"])
            changed_logits = extract_logits(model(changed))
            changed_teacher = teacher_provider.infer(changed, target_size=tuple(changed_logits.shape[-2:]))
            state = self._scur_for_logits(changed_logits, target, changed_teacher, model)
            utilities.append(state["utilities"])
        stack = torch.stack(utilities)
        stable = stack.mean(0) - self.variance_penalty * stack.var(0, unbiased=False).clamp_min(0).sqrt()
        base["stable_utilities"] = stable.detach()
        base["route"] = self._route_from_utilities(stable)
        return base


