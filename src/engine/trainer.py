from pathlib import Path
import csv
from copy import deepcopy
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
        device: torch.device,
        num_classes: int,
        ignore_index: int,
        class_names: List[str],
        ckpt_dir: str,
        max_epochs: int,
        log_interval: int = 20,
        use_amp: bool = False,
        accumulation_steps: int = 1,
        teacher_ensemble=None,
        ema_enabled: bool = False,
        ema_decay: float = 0.999,
    ):
        self.model = model
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = class_names
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.max_epochs = int(max_epochs)
        self.log_interval = int(log_interval)
        self.use_amp = bool(use_amp and torch.cuda.is_available())
        self.accumulation_steps = max(1, int(accumulation_steps))
        self.teacher_ensemble = teacher_ensemble
        self.autocast_device_type = "cuda" if self.device.type == "cuda" else "cpu"
        self.scaler = torch.amp.GradScaler(
            self.autocast_device_type, enabled=self.use_amp
        )
        self.ema_enabled = bool(ema_enabled)
        self.ema_decay = float(ema_decay)
        self.ema_model = None
        if self.ema_enabled:
            self.ema_model = deepcopy(self.model).to(self.device)
            self.ema_model.eval()
            for p in self.ema_model.parameters():
                p.requires_grad_(False)
        self.best_miou = -1.0
        self.nan_warn_log_path = self.ckpt_dir / "nan_warnings.txt"
        self.global_step = 0
        if hasattr(self.criterion, "prepare_model"):
            self.criterion.prepare_model(self.model)

    @staticmethod
    def _extract_logits(model_output):
        if isinstance(model_output, dict):
            return model_output["out"]
        return model_output

    @staticmethod
    def _detach_scalar(value) -> float:
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().mean().item())
        return float(value)

    def _split_loss_output(self, loss_output):
        if isinstance(loss_output, dict):
            total = loss_output.get("total_loss")
            if total is None:
                raise KeyError("loss output dict must contain total_loss")
            stats = {}
            for key, value in loss_output.items():
                if isinstance(value, torch.Tensor):
                    stats[key] = value.detach()
                else:
                    stats[key] = torch.tensor(float(value), device=self.device)
            return total, stats
        return loss_output, {"total_loss": loss_output.detach()}

    @staticmethod
    def _accumulate_stats(target: Dict[str, float], stats: Dict[str, torch.Tensor]) -> None:
        for key, value in stats.items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.numel() == 0:
                continue
            val = float(value.detach().float().mean().item())
            if torch.isfinite(torch.tensor(val)):
                target[key] = target.get(key, 0.0) + val

    @staticmethod
    def _average_stats(stats: Dict[str, float], denom: int) -> Dict[str, float]:
        return {key: value / max(denom, 1) for key, value in stats.items()}

    def _update_ema(self):
        if not self.ema_enabled or self.ema_model is None:
            return
        with torch.no_grad():
            msd = self.model.state_dict()
            for k, v in self.ema_model.state_dict().items():
                src = msd[k].detach()
                if not torch.is_floating_point(v):
                    v.copy_(src)
                else:
                    v.mul_(self.ema_decay).add_(src, alpha=(1.0 - self.ema_decay))

    def _get_eval_model(self):
        if self.ema_enabled and self.ema_model is not None:
            return self.ema_model
        return self.model

    def _compute_loss(
        self,
        batch,
        images,
        masks,
        model_output,
        logits,
        update_confusion: bool = False,
        epoch: Optional[int] = None,
    ):
        if bool(getattr(self.criterion, "requires_costa_kd", False)):
            teacher_info = None
            if self.teacher_ensemble is not None:
                teacher_info = self.teacher_ensemble.infer(
                    images,
                    image_paths=batch.get("image_path", None),
                    target_size=tuple(int(v) for v in logits.shape[-2:]),
                )
            return self.criterion(
                logits,
                masks,
                teacher_info=teacher_info,
                model_output=model_output,
                model=self.model,
                images=images,
                teacher_provider=self.teacher_ensemble,
                image_paths=batch.get("image_path", None),
                update_state=bool(update_confusion),
                epoch=epoch,
                global_step=self.global_step,
            )
        if bool(getattr(self.criterion, "requires_rchd_v3_teacher", False)):
            if self.teacher_ensemble is None:
                raise RuntimeError("criterion requires RCHD v3 teacher but teacher_ensemble is None")
            teacher_info = self.teacher_ensemble.infer(
                images,
                image_paths=batch.get("image_path", None),
                target_size=tuple(int(v) for v in logits.shape[-2:]),
            )
            return self.criterion(
                logits,
                masks,
                teacher_info,
                update_confusion=bool(update_confusion),
                epoch=epoch,
            )
        if bool(getattr(self.criterion, "requires_rchd_v2_teacher", False)):
            if self.teacher_ensemble is None:
                raise RuntimeError("criterion requires RCHD v2 teacher but teacher_ensemble is None")
            teacher_info = self.teacher_ensemble.infer(
                images,
                image_paths=batch.get("image_path", None),
                target_size=tuple(int(v) for v in logits.shape[-2:]),
            )
            return self.criterion(
                logits,
                masks,
                teacher_info,
                update_confusion=bool(update_confusion),
                epoch=epoch,
            )
        if bool(getattr(self.criterion, "requires_rchd_teacher", False)):
            if self.teacher_ensemble is None:
                raise RuntimeError("criterion requires RCHD teacher but teacher_ensemble is None")
            teacher_info = self.teacher_ensemble.infer(images)
            return self.criterion(logits, masks, teacher_info)
        if bool(getattr(self.criterion, "requires_teacher_probs", False)):
            if self.teacher_ensemble is None:
                raise RuntimeError("criterion requires teacher probs but teacher_ensemble is None")
            with torch.no_grad():
                teacher_probs = self.teacher_ensemble.infer_soft_probs(images)
            return self.criterion(logits, masks, teacher_probs)
        if bool(getattr(self.criterion, "requires_model_output", False)):
            return self.criterion(model_output, masks)
        return self.criterion(logits, masks)

    def train_one_epoch(self, loader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_batches = 0
        stat_sums: Dict[str, float] = {}
        conf_mat = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.float64, device="cpu"
        )
        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(loader, start=1):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True).long()
            image_paths = batch.get("image_path", [])

            with torch.amp.autocast(
                device_type=self.autocast_device_type, enabled=self.use_amp
            ):
                model_output = self.model(images)
                logits = self._extract_logits(model_output)
                loss_output = self._compute_loss(
                    batch,
                    images,
                    masks,
                    model_output,
                    logits,
                    update_confusion=True,
                    epoch=epoch,
                )
                loss_raw, loss_stats = self._split_loss_output(loss_output)
                loss = loss_raw / self.accumulation_steps

            if not torch.isfinite(loss_raw):
                path_hint = "withheld"
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open(self.nan_warn_log_path, "a", encoding="utf-8") as f:
                    f.write(
                        f"[{now}] epoch={epoch} batch={batch_idx} "
                        f"loss={loss_raw.item()} sample={path_hint}\n"
                    )
                print(
                    f"[WARN][Train] skip non-finite loss at batch={batch_idx} "
                    f"loss={loss_raw.item()} sample={path_hint}"
                )
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            should_step = (
                batch_idx % self.accumulation_steps == 0 or batch_idx == len(loader)
            )
            if should_step:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self._update_ema()
                self.optimizer.zero_grad(set_to_none=True)

            preds = torch.argmax(logits.detach(), dim=1)
            conf_mat = self._update_confusion_matrix(conf_mat, preds, masks)
            self._accumulate_stats(stat_sums, loss_stats)
            total_batches += 1
            self.global_step += 1

            if self.log_interval > 0 and batch_idx % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                avg = self._average_stats(stat_sums, total_batches)
                extras = []
                for key in (
                    "weighted_ce_loss",
                    "dice_loss",
                    "rkd_loss",
                    "crd_loss",
                    "loss_ce",
                    "loss_resp",
                    "loss_cgmd",
                    "loss_csur",
                    "loss_cbnt",
                    "mean_csur_gate",
                    "active_kd_pixel_ratio",
                    "cbnt_valid_boundary_samples",
                    "cbnt_mean_w1",
                    "loss_coal",
                    "loss_fsa",
                    "loss_topo",
                    "coalition_route_local",
                    "coalition_route_global",
                    "coalition_route_joint",
                    "coalition_interaction_lg",
                    "fsa_relation_error",
                    "topology_active",
                    "mean_disagreement_gate",
                    "mean_local_weight",
                    "mean_global_weight",
                    "loss_kd",
                    "loss_agent",
                    "aekd_weight_local",
                    "aekd_weight_global",
                    "aekd_weight_sum_error",
                    "sckd_gate_local",
                    "sckd_gate_global",
                    "sckd_route_local",
                    "sckd_route_global",
                    "sckd_route_sum_error",
                    "sckd_active_count",
                ):
                    if key in avg:
                        extras.append(f"{key}={avg[key]:.4f}")
                print(
                    f"[Train] Epoch {epoch}/{self.max_epochs} "
                    f"Iter {batch_idx}/{len(loader)} "
                    f"Loss={self._detach_scalar(loss_raw):.4f} "
                    f"AccumStep={self.accumulation_steps} "
                    f"LR={lr:.6e} " + " ".join(extras)
                )

        avg_stats = self._average_stats(stat_sums, total_batches)
        miou, _, mpa = self._compute_metrics_from_confmat(conf_mat)
        avg_stats["loss"] = avg_stats.get("total_loss", 0.0)
        avg_stats["miou"] = miou
        avg_stats["mpa"] = mpa
        return avg_stats

    def _update_confusion_matrix(
        self, conf_mat: torch.Tensor, preds: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        valid_mask = targets != self.ignore_index
        if valid_mask.sum() == 0:
            return conf_mat
        y_true = targets[valid_mask].view(-1).to(torch.int64).cpu()
        y_pred = preds[valid_mask].view(-1).to(torch.int64).cpu()
        indices = y_true * self.num_classes + y_pred
        bincount = torch.bincount(
            indices, minlength=self.num_classes * self.num_classes
        ).reshape(self.num_classes, self.num_classes)
        conf_mat += bincount.to(conf_mat.dtype)
        return conf_mat

    def _compute_iou_from_confmat(
        self, conf_mat: torch.Tensor
    ) -> Tuple[float, List[float]]:
        miou, per_class_iou, _ = self._compute_metrics_from_confmat(conf_mat)
        return miou, per_class_iou

    def _compute_metrics_from_confmat(
        self, conf_mat: torch.Tensor
    ) -> Tuple[float, List[float], float]:
        tp = torch.diag(conf_mat)
        fp = conf_mat.sum(dim=0) - tp
        fn = conf_mat.sum(dim=1) - tp
        denom = tp + fp + fn
        iou = torch.where(denom > 0, tp / denom, torch.zeros_like(tp))
        miou = float(iou.mean().item())
        row_sum = conf_mat.sum(dim=1)
        pa = torch.where(row_sum > 0, tp / row_sum.clamp_min(1.0), torch.zeros_like(tp))
        mpa = float(pa.mean().item())
        return miou, [float(v) for v in iou.tolist()], mpa

    @torch.no_grad()
    def validate(self, loader, epoch: Optional[int] = None) -> Dict[str, object]:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        eval_model = self._get_eval_model()
        eval_model.eval()
        total_batches = 0
        valid_loss_batches = 0
        stat_sums: Dict[str, float] = {}
        conf_mat = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.float64, device="cpu"
        )

        for batch_idx, batch in enumerate(loader, start=1):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True).long()
            model_output = eval_model(images)
            logits = self._extract_logits(model_output)
            loss_output = self._compute_loss(
                batch,
                images,
                masks,
                model_output,
                logits,
                update_confusion=False,
                epoch=epoch,
            )
            loss, loss_stats = self._split_loss_output(loss_output)
            preds = torch.argmax(logits, dim=1)
            if torch.isfinite(loss):
                self._accumulate_stats(stat_sums, loss_stats)
                valid_loss_batches += 1
            else:
                image_paths = batch.get("image_path", [])
                path_hint = "withheld"
                print(
                    f"[WARN][Val] non-finite loss at batch={batch_idx} "
                    f"loss={loss.item()} sample={path_hint}; skip loss accumulation"
                )
            total_batches += 1
            conf_mat = self._update_confusion_matrix(conf_mat, preds, masks)

        avg_stats = self._average_stats(stat_sums, valid_loss_batches)
        miou, per_class_iou, mpa = self._compute_metrics_from_confmat(conf_mat)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        avg_stats["loss"] = avg_stats.get("total_loss", 0.0)
        avg_stats["miou"] = miou
        avg_stats["mpa"] = mpa
        avg_stats["per_class_iou"] = per_class_iou
        return avg_stats

    def _save_checkpoint(self, filename: str, epoch: int, miou: float) -> None:
        ckpt_path = self.ckpt_dir / filename
        save_model = self._get_eval_model()
        payload = {
            "epoch": epoch,
            "best_miou": self.best_miou,
            "val_miou": miou,
            "model_state_dict": save_model.state_dict(),
            "ema_model_state_dict": self.ema_model.state_dict()
            if self.ema_model is not None
            else None,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict()
            if self.scheduler is not None
            else None,
            "criterion_state_dict": self.criterion.state_dict()
            if hasattr(self.criterion, "state_dict")
            else None,
        }
        torch.save(payload, ckpt_path)
        if bool(getattr(self.criterion, "deployment_student_only", False)):
            torch.save(
                {
                    "epoch": epoch,
                    "best_miou": self.best_miou,
                    "val_miou": miou,
                    "model_state_dict": save_model.state_dict(),
                    "class_names": self.class_names,
                    "num_classes": self.num_classes,
                    "ignore_index": self.ignore_index,
                },
                self.ckpt_dir / f"student_only_{filename}",
            )

    def _append_epoch_logs(
        self,
        epoch: int,
        lr: float,
        train_stats: Dict[str, object],
        val_stats: Dict[str, object],
        per_class_iou: List[float],
    ) -> None:
        metrics_path = self.ckpt_dir / "epoch_metrics.csv"
        row = {
            "epoch": int(epoch),
            "lr": float(lr),
            "train_loss": float(train_stats.get("loss", 0.0)),
            "val_loss": float(val_stats.get("loss", 0.0)),
            "train_miou": float(train_stats.get("miou", 0.0)),
            "val_miou": float(val_stats.get("miou", 0.0)),
            "train_mpa": float(train_stats.get("mpa", 0.0)),
            "val_mpa": float(val_stats.get("mpa", 0.0)),
        }
        for key, value in sorted(train_stats.items()):
            if isinstance(value, (int, float)):
                row[f"train_{key}"] = float(value)
        for key, value in sorted(val_stats.items()):
            if isinstance(value, (int, float)):
                row[f"val_{key}"] = float(value)

        if metrics_path.exists() and metrics_path.stat().st_size > 0:
            with open(metrics_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                fieldnames = next(reader)
        else:
            fieldnames = list(row.keys())
        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if metrics_path.stat().st_size == 0:
                writer.writeheader()
            writer.writerow(row)

        class_path = self.ckpt_dir / "class_iou.csv"
        write_header = not class_path.exists() or class_path.stat().st_size == 0
        with open(class_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["epoch", "class_name", "iou"])
            for name, score in zip(self.class_names, per_class_iou):
                writer.writerow([int(epoch), name, f"{float(score):.8f}"])

    def fit(self, train_loader, val_loader, start_epoch: int = 1) -> None:
        for epoch in range(start_epoch, self.max_epochs + 1):
            train_stats = self.train_one_epoch(train_loader, epoch=epoch)
            val_stats = self.validate(val_loader, epoch=epoch)
            train_loss = float(train_stats.get("loss", 0.0))
            val_loss = float(val_stats["loss"])
            train_miou = float(train_stats.get("miou", 0.0))
            miou = float(val_stats["miou"])
            mpa = float(val_stats.get("mpa", 0.0))
            per_class_iou = list(val_stats["per_class_iou"])
            lr = self.optimizer.param_groups[0]["lr"]

            if hasattr(self.criterion, "on_epoch_end"):
                self.criterion.on_epoch_end(epoch=epoch, output_dir=self.ckpt_dir, class_names=self.class_names)
            self._append_epoch_logs(
                epoch=epoch,
                lr=lr,
                train_stats=train_stats,
                val_stats=val_stats,
                per_class_iou=per_class_iou,
            )

            self._save_checkpoint("last.pth", epoch=epoch, miou=miou)
            if miou > self.best_miou:
                self.best_miou = miou
                self._save_checkpoint("best_miou.pth", epoch=epoch, miou=miou)

            if self.scheduler is not None:
                self.scheduler.step()

            class_iou_text = ", ".join(
                [f"{name}:{score:.4f}" for name, score in zip(self.class_names, per_class_iou)]
            )
            rchd_text = " ".join(
                f"{key}={train_stats[key]:.4f}"
                for key in (
                    "weighted_ce_loss",
                    "dice_loss",
                    "rkd_loss",
                    "crd_loss",
                    "mean_teacher_disagreement",
                    "mean_distillation_gate",
                    "mean_disagreement_gate",
                    "mean_local_weight",
                    "mean_global_weight",
                    "loss_resp",
                    "loss_cgmd",
                    "loss_csur",
                    "loss_cbnt",
                    "mean_csur_gate",
                    "active_kd_pixel_ratio",
                    "cbnt_valid_boundary_samples",
                    "cbnt_mean_w1",
                    "loss_coal",
                    "loss_fsa",
                    "loss_topo",
                    "loss_consistency",
                    "coalition_route_local",
                    "coalition_route_global",
                    "coalition_route_joint",
                    "coalition_interaction_lg",
                    "coalition_route_sum_error",
                    "fsa_relation_error",
                    "topology_active",
                    "loss_kd",
                    "loss_agent",
                    "aekd_weight_local",
                    "aekd_weight_global",
                    "aekd_weight_sum_error",
                    "sckd_gate_local",
                    "sckd_gate_global",
                    "sckd_route_local",
                    "sckd_route_global",
                    "sckd_route_sum_error",
                    "sckd_active_count",
                    "sckd_cos_local",
                    "sckd_cos_global",
                )
                if key in train_stats
            )
            print(
                f"[Epoch {epoch}/{self.max_epochs}] "
                f"TrainLoss={train_loss:.4f} ValLoss={val_loss:.4f} "
                f"TrainmIoU={train_miou:.4f} mIoU={miou:.4f} mPA={mpa:.4f} LR={lr:.6e} "
                f"{rchd_text}"
            )
            print(f"[PerClassIoU] {class_iou_text}")
            print(f"[Best] best_miou={self.best_miou:.4f}\n")
