from pathlib import Path
from typing import Any, Dict

import torch

from .classic_models import DeepLabV3PlusLike, SegFormerModel, StandardUNet
from src.utils.pathing import resolve_project_path


def _load_pretrained_checkpoint(model: torch.nn.Module, ckpt_path: str) -> None:
    path = resolve_project_path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"pretrained checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict", payload)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(
        f"[Model] loaded pretrained checkpoint: {path} | "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )


def build_model(model_cfg: Dict[str, Any], num_classes: int) -> torch.nn.Module:
    model_name = model_cfg["name"].lower()

    if model_name in {"deeplabv3plus", "deeplabv3plus_resnet50"}:
        model = DeepLabV3PlusLike(
            num_classes=num_classes,
            pretrained_backbone=bool(model_cfg.get("pretrained_backbone", True)),
            replace_bn_for_bs1=bool(model_cfg.get("replace_bn_for_bs1", True)),
            gn_groups=int(model_cfg.get("gn_groups", 32)),
            dg_module=str(model_cfg.get("dg_module", "none")),
            mixstyle_p=float(model_cfg.get("mixstyle_p", 0.5)),
            mixstyle_alpha=float(model_cfg.get("mixstyle_alpha", 0.1)),
            use_eca=bool(model_cfg.get("use_eca", False)),
            eca_kernel_size=int(model_cfg.get("eca_kernel_size", 3)),
            use_boundary_aux=bool(model_cfg.get("use_boundary_aux", False)),
        )
    elif model_name in {"segformer", "segformer_b0", "segformer_b1", "segformer_b2"}:
        backbone_name = model_cfg.get("backbone_name", "b0")
        model = SegFormerModel(
            num_classes=num_classes,
            backbone_name=backbone_name,
            pretrained_backbone=bool(model_cfg.get("pretrained_backbone", True)),
        )
    else:
        raise ValueError(f"unsupported model name: {model_name}")

    ckpt_path = model_cfg.get("pretrained_checkpoint", "")
    if isinstance(ckpt_path, str) and ckpt_path.strip():
        _load_pretrained_checkpoint(model, ckpt_path)
    else:
        print(
            f"[Model] init model={model_name}, num_classes={num_classes}, "
            f"pretrained_backbone={bool(model_cfg.get('pretrained_backbone', False))}"
        )
    return model
