"""Offline CPU check for the local teacher. No imagery or checkpoints required."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.losses import BoundaryAuxLoss
from src.engine.rchd_v2 import extract_logits
from src.models import build_model


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = yaml.safe_load((ROOT / "configs/local.yaml").read_text(encoding="utf8"))
    model_cfg = dict(cfg["model"], pretrained_backbone=False, pretrained_checkpoint="")
    model = build_model(model_cfg, num_classes=4).train()
    check(type(model.model).__name__ == "DeepLabV3Plus", "Expected a DeepLabV3+ decoder")
    check(cfg["loss"]["name"] == "boundary_aux", "Boundary supervision is disabled")
    weight = cfg["loss"]["boundary_weight"]
    loss = BoundaryAuxLoss(num_classes=4, boundary_weight=weight,
                           main_loss_name=cfg["loss"]["main_loss"])
    image = torch.randn(1, 3, 64, 96)
    target = torch.randint(0, 4, (1, 64, 96))
    target[:, :4, :] = 255
    outputs = model(image)
    masks, edges = outputs["out"], outputs["aux_boundary"]
    check(masks.shape == (1, 4, 64, 96), "Incorrect segmentation shape")
    check(edges.shape == (1, 1, 64, 96), "Incorrect boundary shape")
    check(extract_logits(outputs) is masks, "Distillation must use segmentation logits")
    total = loss(outputs, target)
    truth, valid = loss._build_boundary_target(target)
    edge_loss = F.binary_cross_entropy_with_logits(edges[valid.bool()], truth[valid.bool()])
    torch.testing.assert_close(total, F.cross_entropy(masks, target, ignore_index=255) + weight * edge_loss)
    total.backward()
    for branch in (model.model.encoder, model.model.decoder, model.model.segmentation_head, model.boundary_head):
        gradients = [p.grad for p in branch.parameters() if p.grad is not None]
        check(all(torch.isfinite(g).all() for g in gradients) and any(g.abs().sum() > 0 for g in gradients),
              f"Missing or non-finite gradients in {type(branch).__name__}")
    try:
        loss({"out": masks}, target)
    except ValueError as exc:
        check("aux_boundary" in str(exc), "Unexpected error")
    else:
        raise AssertionError("Missing boundary logits must raise an error")

    model.eval()
    with torch.no_grad():
        restored = build_model(model_cfg, num_classes=4).eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        original, copy = model(image), restored(image)
        for key in ("out", "aux_boundary"):
            torch.testing.assert_close(original[key], copy[key])
        torch.testing.assert_close(original["out"], model.model(image))
    print("Passed local teacher forward, loss, gradients, missing-head and strict round-trip checks.")


if __name__ == "__main__":
    main()
