"""Offline CPU integration test using synthetic images and temporary checkpoints."""
import argparse
import csv
import gc
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1", CUDA_VISIBLE_DEVICES="-1")
import numpy as np
from PIL import Image
import torch
import yaml
from transformers import SegformerConfig

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.coastline_dataset import CoastlineDataset
from src.utils import pathing


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def execute(script, *arguments):
    output = io.StringIO()
    script = str(ROOT / "tools" / script)
    with patch.object(sys, "argv", [script, *map(str, arguments)]), redirect_stdout(output):
        runpy.run_path(script, run_name="__main__")
    log = output.getvalue()
    check("non-finite" not in log and "fallback to random" not in log, log)
    return log


def fixtures(folder):
    rng = np.random.default_rng(42)
    mask = np.resize(np.array([0, 1, 2, 3, 4, 15], dtype=np.uint8), (64, 64))
    for i in range(4):
        image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(image).save(folder / f"rgb{i}.png")
    Image.fromarray(mask).save(folder / "labels.png")
    Image.fromarray(mask.astype(np.uint16)).save(folder / "labels.tif")
    Image.fromarray(mask + 16).save(folder / "invalid.png")
    for name, i in (("train", 0), ("development", 2)):
        (folder / f"{name}.txt").write_text(
            f"rgb{i}.png labels.png\nrgb{i+1}.png labels.tif\n", encoding="utf8")
    cfg = yaml.safe_load((ROOT / "configs/labels.yaml").read_text(encoding="utf8"))
    data = CoastlineDataset("train.txt", 4, raw_id_map=cfg["raw_id_map"],
                            train_id_map=cfg["train_id_map"], mask_decode_mode=cfg["mask_decode_mode"])
    for item in data:
        check(item["mask"][0, :6].tolist() == [255, 0, 1, 2, 3, 255], "Mask mapping")
    data.samples[0] = (data.samples[0][0], str(folder / "invalid.png"))
    try:
        data[0]
    except RuntimeError as exc:
        check(isinstance(exc.__cause__, ValueError), "Expected an invalid-code error")
    else:
        raise AssertionError("Invalid sample was silently accepted or replaced")


def exercise(name, output):
    cfg = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text(encoding="utf8"))
    cfg["model"].update(pretrained_backbone=False, pretrained_checkpoint="")
    cfg["dataset"].update(train_split="train.txt", val_split="development.txt",
                          label_mapping_config=str(ROOT / "configs/labels.yaml"))
    cfg["dataloader"].update(batch_size=2, num_workers=0, pin_memory=False)
    cfg["transform"]["resize"] = [64, 64]
    cfg["train"].update(epochs=1, accumulation_steps=1, amp=False)
    cfg["scheduler"]["warmup_epochs"] = 0
    cfg["experiment"].update(name=name, device="cpu")
    cfg["checkpoint"]["dir"] = str(output)
    if cfg["teacher"]["enabled"]:
        cfg["teacher"].update(local_config="local.yaml", global_config="global_teacher.yaml",
                              local_ckpt="local/best_miou.pth",
                              global_ckpt="global_teacher/best_miou.pth", use_calibration=False)
    config = output / f"{name}.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf8")
    log = execute("train.py", "--config", config)
    check("[DONE]" in log, f"{name} did not finish")
    experiment = output / name
    with (experiment / "epoch_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        row, = csv.DictReader(handle)
    for key in ("train_loss", "val_loss", "val_miou"):
        check(np.isfinite(float(row[key])), f"Non-finite {name} {key}")
    check(float(row["train_loss"]) > 0, "Missing training loss")
    result = execute("eval.py", "--config", config, "--checkpoint",
                     experiment / "best_miou.pth", "--split", "development.txt")
    reported = float(result.split("[Eval] mIoU=")[1].splitlines()[0])
    check(abs(reported - float(row["val_miou"])) <= 0.000051,
          f"{name} disagrees after checkpoint reload")
    print(f"Passed {name} training, validation and checkpoint evaluation.")
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Exercise every supplied UAV template")
    args = parser.parse_args()
    torch.set_num_threads(2)
    students = ["A0", "A3", "A5", "A5b", "A5c", "Equal3", "TwoView", "AE", "SCKD",
                "AE_sel", "COSTA_sel", "SCKD_sel"] if args.all else ["A5"]
    # Only configuration discovery is substituted. Use real, randomly initialised models.
    def synthetic_config(*args, **kwargs):
        return SegformerConfig(hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2],
                               decoder_hidden_size=256)

    with TemporaryDirectory() as tmp, patch.object(pathing, "PROJECT_ROOT", Path(tmp)), \
            patch.object(SegformerConfig, "from_pretrained", side_effect=synthetic_config):
        fixtures(Path(tmp))
        print("Passed direct PNG/TIFF labels and invalid sample checks.")
        for name in ("local", "global_teacher"):
            exercise(name, Path(tmp))
        for name in students:
            with TemporaryDirectory(dir=tmp) as out:
                exercise(name, Path(out))


if __name__ == "__main__":
    main()
