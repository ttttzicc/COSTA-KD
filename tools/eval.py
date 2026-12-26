import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.dataloader import build_dataloader
from src.models import build_model
from src.utils.pathing import resolve_project_path


def parse_args():
    parser = argparse.ArgumentParser("Evaluate segmentation checkpoint")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="启用测试时增强：原图 + 水平翻转 + 垂直翻转，logits 平均",
    )
    parser.add_argument(
        "--postprocess",
        action="store_true",
        help="启用形态学后处理：去小连通域 + 填小孔洞",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=64,
        help="后处理时保留连通域的最小面积阈值",
    )
    parser.add_argument(
        "--hole-kernel",
        type=int,
        default=3,
        help="后处理填孔核大小（奇数）",
    )
    parser.add_argument("--split", help="Explicit evaluation manifest (defaults to development)")
    parser.add_argument("--summary", type=Path, help="New local file for the summed matrix")
    return parser.parse_args()


def load_yaml(path: str):
    with open(resolve_project_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def update_conf_mat(conf_mat, preds, targets, ignore_index, num_classes):
    valid_mask = targets != ignore_index
    if valid_mask.sum() == 0:
        return conf_mat
    y_true = targets[valid_mask].view(-1).to(torch.int64).cpu()
    y_pred = preds[valid_mask].view(-1).to(torch.int64).cpu()
    indices = y_true * num_classes + y_pred
    bincount = torch.bincount(
        indices, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)
    conf_mat += bincount.to(conf_mat.dtype)
    return conf_mat


def compute_iou(conf_mat):
    tp = torch.diag(conf_mat)
    fp = conf_mat.sum(dim=0) - tp
    fn = conf_mat.sum(dim=1) - tp
    denom = tp + fp + fn
    iou = torch.where(denom > 0, tp / denom, torch.zeros_like(tp))
    miou = float(iou.mean().item())
    return miou, [float(v) for v in iou.tolist()]


@torch.no_grad()
def infer_logits_with_tta(model, images: torch.Tensor, enable_tta: bool) -> torch.Tensor:
    if not enable_tta:
        outputs = model(images)
        return outputs["out"] if isinstance(outputs, dict) else outputs

    logits_sum = None
    variants = [
        (images, None),
        (torch.flip(images, dims=[3]), "h"),  # 水平翻转
        (torch.flip(images, dims=[2]), "v"),  # 垂直翻转
    ]
    for aug_img, aug_type in variants:
        outputs = model(aug_img)
        logits = outputs["out"] if isinstance(outputs, dict) else outputs
        if aug_type == "h":
            logits = torch.flip(logits, dims=[3])
        elif aug_type == "v":
            logits = torch.flip(logits, dims=[2])
        logits_sum = logits if logits_sum is None else (logits_sum + logits)
    return logits_sum / float(len(variants))


def remove_small_regions(mask: np.ndarray, class_id: int, min_area: int) -> np.ndarray:
    binary = (mask == class_id).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            mask[labels == label_idx] = 0
    return mask


def fill_small_holes(mask: np.ndarray, class_id: int, kernel_size: int) -> np.ndarray:
    binary = (mask == class_id).astype(np.uint8)
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    hole = (closed == 1) & (binary == 0)
    mask[hole] = class_id
    return mask


def postprocess_prediction(pred: np.ndarray, min_area: int, hole_kernel: int) -> np.ndarray:
    out = pred.copy().astype(np.int64)
    # 去除孤立噪点：水体(1)、建成区(3)
    out = remove_small_regions(out, class_id=1, min_area=min_area)
    out = remove_small_regions(out, class_id=3, min_area=min_area)
    # 填充小孔洞：红树林(0)、滩涂(2)
    out = fill_small_holes(out, class_id=0, kernel_size=hole_kernel)
    out = fill_small_holes(out, class_id=2, kernel_size=hole_kernel)
    return out


@torch.no_grad()
def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    label_cfg = load_yaml(cfg["dataset"]["label_mapping_config"])

    device_str = cfg["experiment"]["device"]
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA 不可用，自动切换到 CPU")
        device_str = "cpu"
    device = torch.device(device_str)

    num_classes = int(label_cfg["num_classes"])
    ignore_index = int(label_cfg["ignore_index"])
    class_names = [
        label_cfg["train_class_names"][k]
        for k in sorted(label_cfg["train_class_names"].keys())
    ]

    _, val_loader = build_dataloader(
        split_file=args.split or cfg["dataset"]["val_split"],
        num_classes=num_classes,
        raw_valid_ids=list(label_cfg["raw_label_schema"].keys()),
        train_id_map=label_cfg["train_id_map"],
        ignore_index=ignore_index,
        mask_decode_mode=label_cfg.get("mask_decode_mode", "none"),
        raw_id_map=label_cfg.get("raw_id_map"),
        batch_size=int(cfg["dataloader"]["batch_size"]),
        num_workers=int(cfg["dataloader"]["num_workers"]),
        shuffle=False,
        pin_memory=bool(cfg["dataloader"]["pin_memory"]),
        resize=cfg["transform"]["resize"],
        normalize_mean=cfg["transform"]["normalize_mean"],
        normalize_std=cfg["transform"]["normalize_std"],
    )

    model = build_model(model_cfg=cfg["model"], num_classes=num_classes).to(device)
    ckpt_path = resolve_project_path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    # A complete checkpoint supplies the parameters, including the backbone.
    model_cfg = dict(cfg["model"], pretrained_backbone=False, pretrained_checkpoint="")
    model = build_model(model_cfg, num_classes=num_classes).to(device)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.float64, device="cpu")

    seen = 0
    for batch in val_loader:
        seen += len(batch["mask"])
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True).long()
        logits = infer_logits_with_tta(model, images, enable_tta=bool(args.tta))
        preds = torch.argmax(logits, dim=1)
        if args.postprocess:
            preds_np = preds.detach().cpu().numpy()
            refined = []
            for i in range(preds_np.shape[0]):
                refined.append(
                    postprocess_prediction(
                        preds_np[i],
                        min_area=int(args.min_area),
                        hole_kernel=int(args.hole_kernel),
                    )
                )
            preds = torch.from_numpy(np.stack(refined, axis=0)).to(masks.device)
        conf_mat = update_conf_mat(conf_mat, preds, masks, ignore_index, num_classes)

    miou, per_class_iou = compute_iou(conf_mat)
    if args.summary:
        with args.summary.open("x", encoding="utf8") as out:
            json.dump({"images": seen, "epoch": int(payload["epoch"]),
                       "matrix": conf_mat.to(torch.int64).tolist()}, out, indent=2)
    print(f"[Eval] checkpoint={ckpt_path}")
    print(f"[Eval] ignore_index={ignore_index}")
    print(f"[Eval] tta={bool(args.tta)} postprocess={bool(args.postprocess)}")
    print("[Eval] confusion_matrix (rows=gt, cols=pred):")
    print(conf_mat.to(torch.int64).numpy())
    print(f"[Eval] mIoU={miou:.4f}")
    for name, score in zip(class_names, per_class_iou):
        print(f"[Eval] IoU/{name}={score:.4f}")


if __name__ == "__main__":
    main()
