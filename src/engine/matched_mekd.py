"""Matched MEKD adapter. Obtain the separate upstream dependency as described in EXPERIMENTS.md."""
from __future__ import annotations

import copy
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import hashlib
from src.models import build_model
from src.engine.trainer import Trainer
from src.engine.losses import MultiClassDiceLoss

_LOADED = None


def check_source(folder):
    """Check the public dependency before importing any of its code."""
    files = ["config.py", "priors.py", "losses.py"] + [
        "models/" + name + ".py" for name in ("__init__", "mekd", "experts", "student", "layers", "stdc")]
    data = b"".join((folder / k).read_bytes().replace(b"\r\n", b"\n") for k in files)
    if hashlib.sha256(data).hexdigest() != "889b2a420cf525923681c4a066d8b47bce968aeca53c5eaaaeae1b39650444a6":
        raise ValueError("MEKD source differs from the supported revision. See EXPERIMENTS.md.")


def _load(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fast_small_object_mask(labels, classes, ignore, threshold):
    """Exactly the upstream four-connected, strict-area-threshold definition."""
    import cv2
    outputs = []
    for image in labels.detach().cpu().numpy():
        result = np.zeros(image.shape, dtype=np.float32)
        for cls in range(classes):
            n, ids, stats, _ = cv2.connectedComponentsWithStats((image == cls).astype(np.uint8), connectivity=4)
            small = np.zeros(n, dtype=np.float32)
            small[1:] = (stats[1:, cv2.CC_STAT_AREA] < threshold).astype(np.float32)
            result = np.maximum(result, small[ids])
        outputs.append(result)
    return torch.from_numpy(np.stack(outputs)).unsqueeze(1).to(labels.device)


def load_upstream(folder):
    global _LOADED
    vendor = Path(folder)
    check_source(vendor)
    if _LOADED is not None:
        return _LOADED
    prefix = "_matched_mekd"
    package = types.ModuleType(prefix)
    package.__path__ = [str(vendor)]
    sys.modules[prefix] = package
    aliases = {key: sys.modules.get(key) for key in ("priors", "losses")}
    try:
        priors = _load(prefix + ".priors", vendor / "priors.py")
        sys.modules["priors"] = priors
        losses = _load(prefix + ".losses", vendor / "losses.py")
        sys.modules["losses"] = losses
        config = _load(prefix + ".config", vendor / "config.py")
        native_small = priors.small_object_mask
        native_percentile = priors.percentile_norm
        priors.small_object_mask = fast_small_object_mask
        priors.percentile_norm = lambda x, **kw: native_percentile(x.float(), **kw)

        def boundary(labels, num_classes, ignore_index, dilate=3):
            # Upstream sqrt(eps) gives a positive baseline even on flat regions.
            # Testing >0 therefore marks every pixel. Remove only that baseline.
            with torch.autocast(device_type=labels.device.type, enabled=False):
                edge = priors.sobel_edge(priors.one_hot(labels, num_classes, ignore_index).float())
                edge = (edge > num_classes * (1e-6 ** 0.5) + 1e-5).float()
                if dilate > 1:
                    edge = F.max_pool2d(edge, dilate, stride=1, padding=dilate // 2)
                return edge
        priors.boundary_mask = boundary

        def safe_bce(pred, target, eps=1e-6):
            with torch.autocast(device_type=pred.device.type, enabled=False):
                pred, target = pred.float(), target.float()
                pos = target.mean().clamp(eps, 1 - eps)
                weight = target * (1 - pos) + (1 - target) * pos
                return F.binary_cross_entropy(pred.clamp(eps, 1 - eps), target, weight=weight)
        losses.balanced_bce = safe_bce

        def supervised(logits, target, class_weights, lambda_dice, num_classes, ignore_index):
            # Class-frequency weights still define UAV priors/prototype/KD weights;
            # the student/experts' CE is unweighted to match this paper's controls.
            valid = target != ignore_index
            if not valid.any():
                return logits.sum() * 0
            ce = F.cross_entropy(logits, target, ignore_index=ignore_index)
            dice = MultiClassDiceLoss(num_classes, ignore_index)(logits, target)
            return ce + float(lambda_dice) * dice
        losses.segmentation_loss = supervised
        models = _load(prefix + ".models", vendor / "models/__init__.py", package=True)
        model_module = sys.modules[prefix + ".models.mekd"]
        expert_module = sys.modules[prefix + ".models.experts"]
        def directional_forward(self, x):
            z = self.norm(x)
            weights = self.dir_weight(z).softmax(1)
            # The public caller omits the required direction argument; pass the
            # already-declared lr/rl/tb/bt key into its corresponding scan.
            y = sum(self.scans[key](z, key) * weights[:, index:index + 1]
                    for index, key in enumerate(("lr", "rl", "tb", "bt")))
            x = x + y
            return x + self.ffn(x), weights
        expert_module.DirectionalMambaBlock.forward = directional_forward
        _LOADED = dict(priors=priors, losses=losses, config=config, models=models,
                       model_module=model_module, native_small=native_small)
    finally:
        for key, original in aliases.items():
            if original is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = original
    return _LOADED


def four_levels(raw):
    levels = list(raw[-4:])
    levels[-1] = F.avg_pool2d(levels[-1], 2, stride=2) if min(levels[-1].shape[-2:]) >= 2 else levels[-1]
    return levels


class FeatureEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.network = encoder
    def forward(self, images):
        return four_levels(self.network(images))


class MatchedStudent(nn.Module):
    def __init__(self, cfg, labels, initialize):
        super().__init__()
        settings = dict(cfg["model"])
        if not initialize:
            settings.update(pretrained_backbone=False, pretrained_checkpoint="")
        self.base = build_model(settings, labels["num_classes"])
    @property
    def out_channels(self):
        return tuple(self.base.model.encoder.out_channels[-4:])
    @property
    def encoder(self):
        return FeatureEncoder(self.base.model.encoder)
    def forward(self, images):
        raw = self.base.model.encoder(images)
        decoder = self.base.model.decoder
        variadic = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in inspect.signature(decoder.forward).parameters.values())
        decoded = decoder(*raw) if variadic else decoder(raw)
        logits = self.base.model.segmentation_head(decoded)
        if logits.shape[-2:] != images.shape[-2:]:
            logits = F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": logits, "features": four_levels(raw)}


def routing_loss(self, alpha, t_logits, m_logits, labels):
    target_labels = F.interpolate(labels.unsqueeze(1).float(), size=t_logits.shape[-2:], mode="nearest").squeeze(1).long()
    t = F.cross_entropy(t_logits.float(), target_labels, ignore_index=self.ignore_index, reduction="none")
    m = F.cross_entropy(m_logits.float(), target_labels, ignore_index=self.ignore_index, reduction="none")
    temperature = self.cfg["loss"]["temperature_route"]
    # Keep the public implementation's [B,2,H,W] distribution in FP32.
    target = torch.stack([torch.exp(-t / temperature), torch.exp(-m / temperature)], dim=1)
    target = target / target.sum(1, keepdim=True).clamp_min(1e-6)
    valid = (target_labels != self.ignore_index).unsqueeze(1)
    kl = F.kl_div(alpha.float().clamp_min(1e-6).log(), target.detach(), reduction="none").sum(1, keepdim=True)
    return (kl * valid).sum() / valid.sum().clamp_min(1)


def reliability(self, t_logits, m_logits):
    qt, qm = t_logits.float().softmax(1), m_logits.float().softmax(1)
    mix = 0.5 * (qt + qm)
    js = 0.5 * (F.kl_div(mix.clamp_min(1e-6).log(), qt, reduction="none").sum(1, keepdim=True)
                + F.kl_div(mix.clamp_min(1e-6).log(), qm, reduction="none").sum(1, keepdim=True))
    consistency, confidence = 1 - js, torch.maximum(qt.max(1, keepdim=True).values, qm.max(1, keepdim=True).values)
    with torch.no_grad():
        momentum = self.cfg["loss"]["ema_threshold_momentum"]
        self.consistency_thr.mul_(momentum).add_(torch.quantile(consistency.flatten(), 0.1) * (1 - momentum))
        self.confidence_thr.mul_(momentum).add_(torch.quantile(confidence.flatten(), 0.1) * (1 - momentum))
    tau = self.cfg["loss"]["temperature_gate"]
    return torch.sigmoid((consistency - self.consistency_thr) / tau) * torch.sigmoid((confidence - self.confidence_thr) / tau)


class MatchedMEKD(nn.Module):
    def __init__(self, cfg, labels, prior, initialize=True, student_factory=None):
        super().__init__()
        upstream = load_upstream(cfg["mekd_source"])
        settings = copy.deepcopy(upstream["config"].DEFAULT_CONFIG)
        settings["dataset"].update(num_classes=labels["num_classes"], ignore_index=labels["ignore_index"],
                                     small_object_threshold=int(prior["small_object_threshold"]))
        settings["loss"]["lambda_dice"] = 1.0
        settings["train"].update({k: cfg["mekd"][k] for k in ("warmup_epochs", "prototype_start_epoch", "uncertainty_start_epoch", "distill_ramp_epochs")})
        settings["model"]["experts"].update(channels=cfg["mekd"]["experts_channels"],
            transformer_layers=cfg["mekd"]["transformer_layers"], transformer_heads=cfg["mekd"]["transformer_heads"], mamba_blocks=cfg["mekd"]["mamba_blocks"])
        frequency = torch.tensor(prior["class_frequency"], dtype=torch.float32)
        weights = upstream["losses"].class_balanced_weights(frequency, settings["loss"]["class_weight_mu"])
        module = upstream["model_module"]
        original = module.STDCFPNStudent
        module.STDCFPNStudent = lambda *a, **k: student_factory() if student_factory else MatchedStudent(cfg, labels, initialize)
        try:
            self.vendor = module.MEKDUAVSeg(settings, weights)
        finally:
            module.STDCFPNStudent = original
        self.vendor._routing_loss = types.MethodType(routing_loss, self.vendor)
        self.vendor._reliability_gate = types.MethodType(reliability, self.vendor)
        self.cfg = settings
        self.prototype_initialized = False
    @property
    def teacher_initialized(self):
        return self.vendor.teacher_side_encoder is not None
    def init_teacher(self):
        if not self.teacher_initialized:
            self.vendor.init_teacher_from_student()
    def forward(self, images):
        return {"out": self.vendor.student(images)["logits"]}
    def train_forward(self, images, masks, epoch):
        global_epoch = epoch - 1
        warmup = self.cfg["train"]["warmup_epochs"]
        stage = "warmup" if global_epoch < warmup else "distill"
        if stage == "distill":
            self.init_teacher()
            for name in ("teacher_side_encoder", "transformer_semantic_expert", "mamba_spatial_expert", "structure_density_predictor"):
                getattr(self.vendor, name).eval()
        return self.vendor(images, masks, stage=stage, epoch_in_stage=max(0, global_epoch - warmup), global_epoch=global_epoch)
    def deployed_state(self):
        return self.vendor.student.base.state_dict()


class MEKDValidationLoss(nn.Module):
    requires_model_output = True
    def __init__(self, labels):
        super().__init__()
        self.ignore = labels["ignore_index"]
        self.dice = MultiClassDiceLoss(labels["num_classes"], self.ignore)
    def prepare_model(self, model):
        pass
    def forward(self, output, target):
        logits = output["out"]
        return F.cross_entropy(logits, target, ignore_index=self.ignore) + self.dice(logits, target)


def training_prior_stats(dataset, labels):
    import cv2
    base = dataset.dataset if hasattr(dataset, "dataset") else dataset
    indices = list(dataset.indices) if hasattr(dataset, "indices") else range(len(base))
    counts = np.zeros(labels["num_classes"], dtype=np.int64)
    areas = []
    for index in indices:
        _, path = base.samples[index]
        raw = base._load_mask_array(path)
        mask = base._remap_raw_to_train(torch.from_numpy(raw.astype(np.int64))).numpy()
        for cls in range(labels["num_classes"]):
            binary = (mask == cls).astype(np.uint8)
            counts[cls] += int(binary.sum())
            _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
            areas.extend(int(v) for v in stats[1:, cv2.CC_STAT_AREA])
    if not counts.sum() or not areas:
        raise ValueError("No valid training labels for MEKD priors")
    return {"class_frequency": (counts / counts.sum()).tolist(), "class_pixels": counts.tolist(),
            "small_object_threshold": max(1, int(np.quantile(areas, 0.3))), "source": "training labels only"}


class MatchedTrainer(Trainer):
    """Maintain one optimiser across both phases and export a student-only checkpoint."""

    def train_one_epoch(self, loader, epoch):
        model = self.model
        proto_start = model.cfg["train"]["prototype_start_epoch"]
        warmup = model.cfg["train"]["warmup_epochs"]
        if epoch - 1 == proto_start and not model.prototype_initialized:
            model.eval()
            with torch.no_grad():
                for batch in loader:
                    images, masks = batch["image"].to(self.device), batch["mask"].to(self.device)
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        result = model.train_forward(images, masks, epoch)
                    model.vendor.update_prototypes(result["t_feat"], masks)
            model.prototype_initialized = True
        model.train()
        cm = torch.zeros((self.num_classes, self.num_classes), dtype=torch.float64)
        sums, batches = {}, 0
        self.optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader, 1):
            images, masks = batch["image"].to(self.device), batch["mask"].to(self.device)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                result = model.train_forward(images, masks, epoch)
                raw = result["loss"]
                loss = raw / self.accumulation_steps
            if not torch.isfinite(raw):
                raise FloatingPointError("Non-finite MEKD loss; run stopped instead of hiding a failed batch")
            self.scaler.scale(loss).backward()
            if index % self.accumulation_steps == 0 or index == len(loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            if epoch - 1 < warmup and epoch - 1 >= proto_start:
                model.vendor.update_prototypes(result["t_feat"], masks)
            cm = self._update_confusion_matrix(cm, result["logits"].argmax(1), masks)
            for key, value in result.items():
                if isinstance(value, torch.Tensor) and value.numel() == 1:
                    sums[key] = sums.get(key, 0.0) + float(value.detach())
            batches += 1
            self.global_step += 1
            if index % self.log_interval == 0:
                print("[MEKD] epoch", epoch, "batch", index, "/", len(loader), "loss", sums["loss"] / batches)
        miou, per_class, mpa = self._compute_metrics_from_confmat(cm)
        return {**{k: v / batches for k, v in sums.items()}, "miou": miou, "mpa": mpa, "per_class_iou": per_class}

    def _save_checkpoint(self, filename, epoch, miou):
        torch.save({"model_state_dict": self.model.deployed_state(),
                    "epoch": epoch, "val_miou": float(miou),
                    "best_miou": max(float(miou), self.best_miou)},
                   self.ckpt_dir / filename)
