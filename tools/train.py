import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR, StepLR

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.dataloader import build_dataloader
from src.engine.trainer import Trainer
from src.engine.losses import BoundaryAuxLoss, JointLoss, KD_CE_Loss, OHEMCELoss, RCHDLoss
from src.engine.teacher import EnsembleTeacher
from src.engine.rchd import RCHDTeacherEnsemble
from src.engine.rchd_v2 import RCHDLossV2, RCHDTeacherProviderV2
from src.engine.rchd_v3 import RCHDLossV3, RCHDTeacherProviderV3
from src.engine.costa_kd import (
    COSTAKDLoss,
    COSTAKDTeacherProvider,
    apply_costa_stage_trainability,
    build_costa_param_groups,
)
from src.engine.adaptive_kd import AEKDLoss, SCKDStrictLoss
from src.models import build_model
from src.utils.pathing import resolve_project_path


def parse_args():
    parser = argparse.ArgumentParser("Train semantic segmentation baseline")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="训练配置文件路径",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="可选，恢复训练的 checkpoint 路径",
    )
    parser.add_argument("--seed", type=int, help="Override the student seed")
    return parser.parse_args()


def load_yaml(path: str):
    with open(resolve_project_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_torch_runtime():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def build_scheduler(optimizer, cfg_scheduler: dict, max_epochs: int):
    name = cfg_scheduler["name"].lower()
    if name == "step":
        return StepLR(
            optimizer,
            step_size=int(cfg_scheduler.get("step_size", 20)),
            gamma=float(cfg_scheduler.get("gamma", 0.5)),
        )
    if name == "poly":
        power = float(cfg_scheduler.get("power", 0.9))

        def lr_lambda(epoch_idx: int):
            progress = min(float(epoch_idx) / float(max_epochs), 1.0)
            return (1.0 - progress) ** power

        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    if name == "cosine":
        warmup_epochs = int(cfg_scheduler.get("warmup_epochs", 0))
        min_lr_ratio = float(cfg_scheduler.get("min_lr_ratio", 1e-3))
        t_max = max(1, max_epochs - warmup_epochs)
        eta_min = float(optimizer.param_groups[0]["lr"]) * min_lr_ratio
        cosine = CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        if warmup_epochs > 0:
            warmup = LinearLR(
                optimizer,
                start_factor=float(cfg_scheduler.get("warmup_start_factor", 0.1)),
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            return SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        return cosine
    raise ValueError(f"unsupported scheduler name: {name}")


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    label_cfg = load_yaml(cfg["dataset"]["label_mapping_config"])

    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
        cfg["experiment"]["name"] += "_seed" + str(args.seed)
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    configure_torch_runtime()

    device_str = cfg["experiment"]["device"]
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，自动切换到 CPU")
        device_str = "cpu"
    device = torch.device(device_str)

    exp_name = cfg["experiment"]["name"]
    checkpoint_cfg = cfg.get("checkpoint", {})
    ckpt_dir = resolve_project_path(checkpoint_cfg["dir"]) / exp_name
    fail_if_exists = bool(checkpoint_cfg.get("fail_if_exists", False))
    if fail_if_exists and ckpt_dir.exists():
        raise FileExistsError(f"target run directory already exists: {ckpt_dir}")

    num_classes = int(label_cfg["num_classes"])
    ignore_index = int(label_cfg["ignore_index"])
    class_names = [
        label_cfg["train_class_names"][k]
        for k in sorted(label_cfg["train_class_names"].keys())
    ]

    aug_cfg = cfg.get("augmentation", {})
    sampler_cfg = cfg.get("sampler", {})
    _, train_loader = build_dataloader(
        split_file=cfg["dataset"]["train_split"],
        num_classes=num_classes,
        raw_valid_ids=list(label_cfg["raw_label_schema"].keys()),
        train_id_map=label_cfg["train_id_map"],
        ignore_index=ignore_index,
        mask_decode_mode=label_cfg.get("mask_decode_mode", "none"),
        raw_id_map=label_cfg.get("raw_id_map"),
        batch_size=int(cfg["dataloader"]["batch_size"]),
        num_workers=int(cfg["dataloader"]["num_workers"]),
        shuffle=bool(cfg["dataloader"]["shuffle_train"]),
        pin_memory=bool(cfg["dataloader"]["pin_memory"]),
        resize=cfg["transform"]["resize"],
        normalize_mean=cfg["transform"]["normalize_mean"],
        normalize_std=cfg["transform"]["normalize_std"],
        train_mode=True,
        aug_profile=str(aug_cfg.get("policy", "basic")),
        strong_aug=bool(aug_cfg.get("strong_aug", False)),
        color_jitter_p=float(aug_cfg.get("color_jitter_p", 0.8)),
        brightness_contrast_p=float(aug_cfg.get("brightness_contrast_p", 0.8)),
        use_class_aware_sampler=bool(sampler_cfg.get("use_class_aware_sampler", False)),
        minority_train_ids=sampler_cfg.get("minority_train_ids"),
        sampler_boost_factor=float(sampler_cfg.get("boost_factor", 2.0)),
        sampler_num_samples=int(sampler_cfg.get("num_samples", 0)),
    )
    _, val_loader = build_dataloader(
        split_file=cfg["dataset"]["val_split"],
        num_classes=num_classes,
        raw_valid_ids=list(label_cfg["raw_label_schema"].keys()),
        train_id_map=label_cfg["train_id_map"],
        ignore_index=ignore_index,
        mask_decode_mode=label_cfg.get("mask_decode_mode", "none"),
        raw_id_map=label_cfg.get("raw_id_map"),
        batch_size=int(cfg["dataloader"]["batch_size"]),
        num_workers=int(cfg["dataloader"]["num_workers"]),
        shuffle=bool(cfg["dataloader"]["shuffle_val"]),
        pin_memory=bool(cfg["dataloader"]["pin_memory"]),
        resize=cfg["transform"]["resize"],
        normalize_mean=cfg["transform"]["normalize_mean"],
        normalize_std=cfg["transform"]["normalize_std"],
        train_mode=False,
        aug_profile="basic",
        strong_aug=False,
    )

    trainer_type = Trainer
    if cfg.get("loss", {}).get("name") == "matched_mekd":
        if args.resume:
            raise ValueError("MEKD exports student weights only. Start a new training run.")
        from src.engine.matched_mekd import MatchedMEKD, MatchedTrainer, training_prior_stats
        prior = training_prior_stats(train_loader.dataset, label_cfg)
        model = MatchedMEKD(cfg, label_cfg, prior).to(device)
        trainer_type = MatchedTrainer
    else:
        model = build_model(model_cfg=cfg["model"], num_classes=num_classes).to(device)
    print(f"[Model] active={cfg['model']['name']}, num_classes={num_classes}")

    costa_cfg = cfg.get("costa", {})
    stage_a_checkpoint = str(costa_cfg.get("stage_a_checkpoint", "") or "").strip()
    if stage_a_checkpoint and not args.resume:
        stage_path = resolve_project_path(stage_a_checkpoint)
        if not stage_path.exists():
            raise FileNotFoundError(f"COSTA-KD stage_a_checkpoint not found: {stage_path}")
        payload = torch.load(stage_path, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"[COSTA-KD] loaded stage_a_checkpoint={stage_path} | "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )

    loss_cfg = cfg.get("loss", {"name": "ce"})
    loss_name = str(loss_cfg.get("name", "ce")).lower()
    teacher_cfg = cfg.get("teacher", {})
    teacher_ensemble = None
    if bool(teacher_cfg.get("enabled", False)):
        teacher_type = str(teacher_cfg.get("type", teacher_cfg.get("kind", "legacy"))).lower()
        if teacher_type == "rchd":
            teacher_ensemble = RCHDTeacherEnsemble(
                cnn_config=str(teacher_cfg["cnn_config"]),
                cnn_ckpt=str(teacher_cfg["cnn_ckpt"]),
                transformer_config=str(teacher_cfg["transformer_config"]),
                transformer_ckpt=str(teacher_cfg["transformer_ckpt"]),
                num_classes=num_classes,
                device=device,
                fusion_mode=str(teacher_cfg.get("fusion_mode", "full_reliability")),
                calibration_path=str(teacher_cfg.get("calibration_path", "")),
                expertise_path=str(teacher_cfg.get("expertise_path", "")),
                use_calibration=bool(teacher_cfg.get("use_calibration", True)),
                alpha=float(teacher_cfg.get("alpha", 1.0)),
                beta=float(teacher_cfg.get("beta", 1.0)),
                weight_temperature=float(teacher_cfg.get("weight_temperature", 0.5)),
                enable_gate=bool(teacher_cfg.get("enable_gate", True)),
                disagreement_min_weight=float(teacher_cfg.get("disagreement_min_weight", 0.1)),
                legacy_weights_cnn=teacher_cfg.get("legacy_weights_cnn"),
                legacy_weights_transformer=teacher_cfg.get("legacy_weights_transformer"),
            )
            print("[INFO] RCHDTeacherEnsemble enabled")
        elif teacher_type in {"rchd_v2", "rchd2"}:
            teacher_ensemble = RCHDTeacherProviderV2(
                local_config=str(teacher_cfg["local_config"]),
                local_ckpt=str(teacher_cfg["local_ckpt"]),
                global_config=str(teacher_cfg["global_config"]),
                global_ckpt=str(teacher_cfg["global_ckpt"]),
                num_classes=num_classes,
                device=device,
                class_names=class_names,
                temperature_path=str(teacher_cfg.get("temperature_path", teacher_cfg.get("calibration_path", ""))),
                use_calibration=bool(teacher_cfg.get("use_calibration", True)),
                local_temperature=teacher_cfg.get("local_temperature"),
                global_temperature=teacher_cfg.get("global_temperature"),
                online_teacher_forward=bool(teacher_cfg.get("online_teacher_forward", True)),
                cache_dir=str(teacher_cfg.get("cache_dir", "")),
                cache_resolution=teacher_cfg.get("cache_resolution", [256, 256]),
                validate_cache=bool(teacher_cfg.get("validate_cache", True)),
                cache_strict_checkpoint=bool(teacher_cfg.get("cache_strict_checkpoint", True)),
                hash_checkpoints=bool(teacher_cfg.get("hash_checkpoints", False)),
            )
            teacher_ensemble.assert_teachers_frozen()
            print("[INFO] RCHDTeacherProviderV2 enabled")
        elif teacher_type in {"costa_kd", "costa", "v4_costa"}:
            teacher_ensemble = COSTAKDTeacherProvider(
                local_config=str(teacher_cfg["local_config"]),
                local_ckpt=str(teacher_cfg["local_ckpt"]),
                global_config=str(teacher_cfg["global_config"]),
                global_ckpt=str(teacher_cfg["global_ckpt"]),
                num_classes=num_classes,
                device=device,
                class_names=class_names,
                temperature_path=str(teacher_cfg.get("temperature_path", teacher_cfg.get("calibration_path", ""))),
                use_calibration=bool(teacher_cfg.get("use_calibration", True)),
                local_temperature=teacher_cfg.get("local_temperature"),
                global_temperature=teacher_cfg.get("global_temperature"),
                online_teacher_forward=bool(teacher_cfg.get("online_teacher_forward", True)),
                cache_dir=str(teacher_cfg.get("cache_dir", "")),
                cache_resolution=teacher_cfg.get("cache_resolution", [256, 256]),
                validate_cache=bool(teacher_cfg.get("validate_cache", True)),
                cache_strict_checkpoint=bool(teacher_cfg.get("cache_strict_checkpoint", True)),
                hash_checkpoints=bool(teacher_cfg.get("hash_checkpoints", False)),
            )
            teacher_ensemble.assert_teachers_frozen()
            print("[INFO] COSTAKDTeacherProvider enabled")
        elif teacher_type in {"rchd_v3", "rchd3", "csur_cbnt"}:
            teacher_ensemble = RCHDTeacherProviderV3(
                local_config=str(teacher_cfg["local_config"]),
                local_ckpt=str(teacher_cfg["local_ckpt"]),
                global_config=str(teacher_cfg["global_config"]),
                global_ckpt=str(teacher_cfg["global_ckpt"]),
                num_classes=num_classes,
                device=device,
                class_names=class_names,
                temperature_path=str(teacher_cfg.get("temperature_path", teacher_cfg.get("calibration_path", ""))),
                use_calibration=bool(teacher_cfg.get("use_calibration", True)),
                local_temperature=teacher_cfg.get("local_temperature"),
                global_temperature=teacher_cfg.get("global_temperature"),
                online_teacher_forward=bool(teacher_cfg.get("online_teacher_forward", True)),
                cache_dir=str(teacher_cfg.get("cache_dir", "")),
                cache_resolution=teacher_cfg.get("cache_resolution", [256, 256]),
                validate_cache=bool(teacher_cfg.get("validate_cache", True)),
                cache_strict_checkpoint=bool(teacher_cfg.get("cache_strict_checkpoint", True)),
                hash_checkpoints=bool(teacher_cfg.get("hash_checkpoints", False)),
            )
            teacher_ensemble.assert_teachers_frozen()
            print("[INFO] RCHDTeacherProviderV3 enabled")
        else:
            teacher_ensemble = EnsembleTeacher(
                config1=str(teacher_cfg["config1"]),
                ckpt1=str(teacher_cfg["ckpt1"]),
                config2=str(teacher_cfg["config2"]),
                ckpt2=str(teacher_cfg["ckpt2"]),
                num_classes=num_classes,
                device=device,
                weights1=teacher_cfg.get("weights_v15", [0.5, 0.8, 0.8, 0.3]),
                weights2=teacher_cfg.get("weights_v24", [0.5, 0.2, 0.2, 0.7]),
            )
            print("[INFO] EnsembleTeacher enabled")
    if loss_name == "matched_mekd":
        from src.engine.matched_mekd import MEKDValidationLoss
        criterion = MEKDValidationLoss(label_cfg)
    elif loss_name == "joint":
        criterion = JointLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"kd_ce", "kd"}:
        criterion = KD_CE_Loss(
            ignore_index=ignore_index,
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            kd_weight=float(loss_cfg.get("kd_weight", 0.3)),
            temperature=float(loss_cfg.get("temperature", 2.0)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"rchd", "rchd_loss"}:
        criterion = RCHDLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            lambda_ce=float(loss_cfg.get("lambda_ce", loss_cfg.get("ce_weight", 1.0))),
            lambda_dice=float(loss_cfg.get("lambda_dice", loss_cfg.get("dice_weight", 1.0))),
            lambda_rkd=float(loss_cfg.get("lambda_rkd", 1.0)),
            lambda_crd=float(loss_cfg.get("lambda_crd", 0.1)),
            distillation_temperature=float(loss_cfg.get("distillation_temperature", loss_cfg.get("temperature", 4.0))),
            class_weights=loss_cfg.get("class_weights"),
            confusion_path=str(loss_cfg.get("confusion_path", teacher_cfg.get("confusion_path", ""))),
            use_crd=bool(loss_cfg.get("use_crd", True)),
        )
    elif loss_name in {"rchd_v2", "rchd2", "rchd_loss_v2"}:
        criterion = RCHDLossV2(
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_names=class_names,
            lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
            lambda_resp=float(loss_cfg.get("lambda_resp", 0.3)),
            lambda_cgmd=float(loss_cfg.get("lambda_cgmd", 0.1)),
            temperature=float(loss_cfg.get("temperature", 2.0)),
            alpha=float(loss_cfg.get("alpha", 0.5)),
            beta_u=float(loss_cfg.get("beta_u", 1.0)),
            beta_e=float(loss_cfg.get("beta_e", 2.0)),
            beta_d=float(loss_cfg.get("beta_d", 2.0)),
            rho=float(loss_cfg.get("rho", 0.9)),
            gate_min=float(loss_cfg.get("gate_min", 0.05)),
            resp_warmup_epochs=int(loss_cfg.get("resp_warmup_epochs", 5)),
            confusion_warmup_epochs=int(loss_cfg.get("confusion_warmup_epochs", 10)),
            cgmd_warmup_epochs=int(loss_cfg.get("cgmd_warmup_epochs", 5)),
            boundary_radius=int(loss_cfg.get("boundary_radius", 3)),
            boundary_mode=str(loss_cfg.get("boundary_mode", "distance")),
            enable_reliability=bool(loss_cfg.get("enable_reliability", True)),
            enable_equivariance=bool(loss_cfg.get("enable_equivariance", True)),
            equivariance_mode=str(loss_cfg.get("equivariance_mode", "random")),
            enable_structure_prior=bool(loss_cfg.get("enable_structure_prior", True)),
            enable_disagreement_gate=bool(loss_cfg.get("enable_disagreement_gate", True)),
            enable_cgmd=bool(loss_cfg.get("enable_cgmd", True)),
            use_dynamic_confusion=bool(loss_cfg.get("use_dynamic_confusion", True)),
            fixed_confusion_pairs=loss_cfg.get("fixed_confusion_pairs"),
            edge_min=float(loss_cfg.get("edge_min", 1e-6)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"costa_kd", "costa", "v4_costa"}:
        from src.engine.controls import MatchedAppearanceLoss, ConfigurableCOSTA
        constructor = COSTAKDLoss
        extra = {}
        if cfg.get("matched_supervised_views", False):
            constructor = MatchedAppearanceLoss
        elif "perturbation" in cfg:
            constructor = ConfigurableCOSTA
            extra["perturbation"] = cfg["perturbation"]
        criterion = constructor(
            **extra,
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_names=class_names,
            stage=str(costa_cfg.get("stage", loss_cfg.get("stage", "B"))),
            lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
            lambda_dice=float(loss_cfg.get("lambda_dice", 1.0)),
            temperature=float(loss_cfg.get("temperature", 2.0)),
            class_weights=loss_cfg.get("class_weights"),
            fsa=loss_cfg.get("fsa", cfg.get("fsa", {})),
            scur=loss_cfg.get("scur", cfg.get("scur", {})),
            pgtd=loss_cfg.get("pgtd", cfg.get("pgtd", {})),
            robust_consistency=loss_cfg.get("robust_consistency", cfg.get("robust_consistency", {})),
            gradient_diagnostics=loss_cfg.get("gradient_diagnostics", cfg.get("gradient_diagnostics", {})),
        )
    elif loss_name in {"ae_kd", "aekd"}:
        criterion = AEKDLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
            lambda_dice=float(loss_cfg.get("lambda_dice", 1.0)),
            lambda_kd=float(loss_cfg.get("lambda_kd", loss_cfg.get("alpha", 0.9))),
            temperature=float(loss_cfg.get("temperature", loss_cfg.get("kd_T", 4.0))),
            tolerance_c=float(loss_cfg.get("tolerance_c", loss_cfg.get("C", 0.6))),
            normalize_gradients=bool(loss_cfg.get("normalize_gradients", True)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"sckd", "sckd_strict"}:
        criterion = SCKDStrictLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
            lambda_dice=float(loss_cfg.get("lambda_dice", 1.0)),
            lambda_kd=float(loss_cfg.get("lambda_kd", loss_cfg.get("alpha", 0.9))),
            temperature=float(loss_cfg.get("temperature", 1.0)),
            cosine_threshold=float(loss_cfg.get("cosine_threshold", 0.0)),
            normalize_active_gates=bool(loss_cfg.get("normalize_active_gates", False)),
            use_all_parameters=bool(loss_cfg.get("use_all_parameters", True)),
            proxy_parameter_selector=str(loss_cfg.get("proxy_parameter_selector", "classifier,segmentation_head,head")),
            max_proxy_tensors=int(loss_cfg.get("max_proxy_tensors", 8)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"rchd_v3", "rchd3", "csur_cbnt"}:
        criterion = RCHDLossV3(
            num_classes=num_classes,
            ignore_index=ignore_index,
            class_names=class_names,
            lambda_ce=float(loss_cfg.get("lambda_ce", 1.0)),
            lambda_csur=float(loss_cfg.get("lambda_csur", 0.3)),
            lambda_cbnt=float(loss_cfg.get("lambda_cbnt", 0.1)),
            temperature=float(loss_cfg.get("temperature", 2.0)),
            boundary_temperature=float(loss_cfg.get("boundary_temperature", 1.0)),
            beta_e=float(loss_cfg.get("beta_e", 2.0)),
            utility_threshold=float(loss_cfg.get("utility_threshold", 0.0)),
            filter_negative_utility=bool(loss_cfg.get("filter_negative_utility", True)),
            routing_mode=str(loss_cfg.get("routing_mode", "csur")),
            stability_mode=str(loss_cfg.get("stability_mode", "average_hv")),
            enable_stability=bool(loss_cfg.get("enable_stability", True)),
            enable_cbnt=bool(loss_cfg.get("enable_cbnt", True)),
            enable_confusion_weighting=bool(loss_cfg.get("enable_confusion_weighting", True)),
            csur_warmup_epochs=int(loss_cfg.get("csur_warmup_epochs", 5)),
            cbnt_warmup_epochs=int(loss_cfg.get("cbnt_warmup_epochs", 10)),
            confusion_warmup_epochs=int(loss_cfg.get("confusion_warmup_epochs", 10)),
            confusion_ema=float(loss_cfg.get("confusion_ema", 0.9)),
            confusion_gamma=float(loss_cfg.get("confusion_gamma", 1.0)),
            max_pair_weight=float(loss_cfg.get("max_pair_weight", 3.0)),
            normal_half_length=int(loss_cfg.get("normal_half_length", 5)),
            normal_sampling_step=float(loss_cfg.get("normal_sampling_step", 1.0)),
            max_boundary_samples_per_batch=int(loss_cfg.get("max_boundary_samples_per_batch", 512)),
            boundary_mass_min=float(loss_cfg.get("boundary_mass_min", 1e-4)),
            stratified_boundary_sampling=bool(loss_cfg.get("stratified_boundary_sampling", True)),
            virtual_eta=float(loss_cfg.get("virtual_eta", 0.1)),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name in {"boundary_aux", "boundary"}:
        criterion = BoundaryAuxLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            boundary_weight=float(loss_cfg.get("boundary_weight", 0.1)),
            main_loss_name=str(loss_cfg.get("main_loss", "ce")),
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        )
    elif loss_name in {"ohem_ce", "ohem"}:
        criterion = OHEMCELoss(
            ignore_index=ignore_index,
            keep_ratio=float(loss_cfg.get("keep_ratio", 0.7)),
            thresh=loss_cfg.get("thresh"),
            class_weights=loss_cfg.get("class_weights"),
        )
    elif loss_name == "ce":
        ce_tensor = None
        if loss_cfg.get("class_weights") is not None:
            ce_tensor = torch.tensor(loss_cfg["class_weights"], dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=ce_tensor)
    else:
        raise ValueError(f"unsupported loss name: {loss_name}")
    base_lr = float(cfg["optimizer"]["lr"])
    weight_decay = float(cfg["optimizer"]["weight_decay"])
    adaptive_kd_names = {"ae_kd", "aekd", "sckd", "sckd_strict"}
    if loss_name in {"costa_kd", "costa", "v4_costa", "matched_mekd"}:
        if loss_name != "matched_mekd":
            apply_costa_stage_trainability(model, costa_cfg)
        optimizer_params = build_costa_param_groups(
            model=model,
            criterion=criterion,
            base_lr=base_lr,
            weight_decay=weight_decay,
            costa_cfg=costa_cfg,
        )
        if not optimizer_params:
            raise RuntimeError("COSTA-KD optimizer has no trainable parameters")
        optimizer = AdamW(optimizer_params, lr=base_lr, weight_decay=weight_decay)
    elif loss_name in adaptive_kd_names:
        criterion_params = [p for p in criterion.parameters() if p.requires_grad]
        if criterion_params:
            optimizer = AdamW(
                [
                    {"params": model.parameters(), "lr": base_lr, "weight_decay": weight_decay},
                    {"params": criterion_params, "lr": base_lr, "weight_decay": weight_decay},
                ],
                lr=base_lr,
                weight_decay=weight_decay,
            )
        else:
            optimizer = AdamW(
                model.parameters(),
                lr=base_lr,
                weight_decay=weight_decay,
            )
    else:
        optimizer = AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=weight_decay,
        )
    max_epochs = int(cfg["train"]["epochs"])
    scheduler = build_scheduler(
        optimizer, cfg_scheduler=cfg["scheduler"], max_epochs=max_epochs
    )

    ckpt_dir.mkdir(parents=True, exist_ok=not fail_if_exists)
    with open(ckpt_dir / "resolved_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    trainer = trainer_type(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_classes=num_classes,
        ignore_index=ignore_index,
        class_names=class_names,
        ckpt_dir=str(ckpt_dir),
        max_epochs=max_epochs,
        log_interval=int(cfg["train"]["log_interval"]),
        use_amp=bool(cfg["train"].get("amp", False)),
        accumulation_steps=int(cfg["train"].get("accumulation_steps", 1)),
        teacher_ensemble=teacher_ensemble,
        ema_enabled=bool(cfg.get("ema", {}).get("enabled", False)),
        ema_decay=float(cfg.get("ema", {}).get("decay", 0.999)),
    )

    start_epoch = 1
    if args.resume:
        resume_path = resolve_project_path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if trainer.ema_model is not None and payload.get("ema_model_state_dict") is not None:
            trainer.ema_model.load_state_dict(payload["ema_model_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("criterion_state_dict") is not None:
            trainer.criterion.load_state_dict(payload["criterion_state_dict"], strict=False)
        trainer.best_miou = float(payload.get("best_miou", -1.0))
        start_epoch = int(payload["epoch"]) + 1
        print(f"[INFO] Resume from {resume_path}, start_epoch={start_epoch}")

    print(f"[INFO] Experiment={exp_name}")
    print(f"[INFO] Device={device}")
    print(f"[INFO] NumClasses={num_classes}, IgnoreIndex={ignore_index}")
    print(
        f"[INFO] TrainSamples={len(train_loader.dataset)}, ValSamples={len(val_loader.dataset)}"
    )
    print(f"[INFO] CheckpointDir={ckpt_dir}")
    print(f"[INFO] Loss={loss_name}")

    trainer.fit(train_loader=train_loader, val_loader=val_loader, start_epoch=start_epoch)
    print("[DONE] Training finished.")


if __name__ == "__main__":
    main()
