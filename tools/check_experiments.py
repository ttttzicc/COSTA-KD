"""Offline checks of site boundaries, LoveDA selection and synthetic training."""
import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1")
sys.path.insert(0, str(Path(__file__).absolute().parent))
import experiments as exp


def check_splits():
    sites = {k: [(k, n) for n in range(size)] for k, size in zip(exp.SITES, (927, 190, 50, 40, 40))}
    sizes = [(130, 190, 927), (1007, 50, 190), (1157, 40, 50), (1167, 40, 40), (280, 927, 40)]
    catalog = [(site, *pair) for site in exp.SITES for pair in sites[site]]
    catalog.sort(key=lambda row: row[2])
    for i, (site, parts) in enumerate(exp.folds(catalog)):
        exp.require(parts["train"] == [(k, n) for tag, k, n in catalog
                                      if tag not in (site, exp.SITES[(i+1) % 5])], "Order changed")
        exp.require(tuple(map(len, parts.values())) == sizes[i], "Fold size")
        exp.require(parts["test"] == sites[site] and parts["dev"] == sites[exp.SITES[(i+1) % 5]],
                    "Unexpected site")
        exp.require(len(set(sum(parts.values(), []))) == 1247, "Site overlap")
    train = [(f"{domain}/{i}.png", i) for domain in ("Urban", "Rural") for i in range(1261)]
    val = [(f"Val/{i}.png", i) for i in range(1669)]
    parts = exp.loveda(train, val)
    exp.require(parts == exp.loveda(train[::-1], val), "Order affected LoveDA selection")
    exp.require(list(map(len, parts.values())) == [2018, 504, 1669], "LoveDA sizes")
    exp.require(set(parts["dev"] + parts["train"]) == set(train) and parts["test"] == val,
                "Official validation leaked into selection")
    print("Passed all fold and internal selection checks.")


def exercise(protocol, upstream):
    import numpy as np
    import torch
    import yaml
    from PIL import Image
    from transformers import SegformerConfig
    from check_pipeline import execute, pathing

    def architecture(identifier, **kwargs):
        depths = [3, 4, 6, 3] if "b2-" in identifier else [2, 2, 2, 2]
        return SegformerConfig(hidden_sizes=[64, 128, 320, 512], depths=depths,
                               decoder_hidden_size=768 if "b2-" in identifier else 256)

    torch.set_num_threads(2)
    classes = 7 if protocol == "loveda" else 4
    with TemporaryDirectory() as tmp, patch.object(pathing, "PROJECT_ROOT", Path(tmp)), \
            patch.object(SegformerConfig, "from_pretrained", side_effect=architecture):
        folder = Path(tmp)
        rng = np.random.default_rng(42)
        for role in ("train", "dev"):
            lines = []
            for i in range(2):
                stem = role + str(i)
                Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(folder / (stem+".png"))
                Image.fromarray(rng.integers(0, classes+1, (64, 64), dtype=np.uint8)).save(folder / (stem+"_mask.png"))
                lines.append(f"{stem}.png {stem}_mask.png\n")
            (folder / (role + ".txt")).write_text("".join(lines), encoding="utf8")
        for method, seed in exp.jobs(protocol):
            if seed != 42:
                continue
            cfg = exp.configure(protocol, folder, method, seed, upstream)
            cfg["experiment"]["device"] = "cpu"
            cfg["model"]["pretrained_backbone"] = False
            cfg["transform"]["resize"] = [64, 64]
            cfg["dataloader"].update(num_workers=0, pin_memory=False)
            cfg["scheduler"]["warmup_epochs"] = 0
            cfg["train"].update(epochs=1, accumulation_steps=1, amp=False)
            if method == "MEKD":
                cfg["train"]["epochs"] = 3
                cfg["mekd"].update(warmup_epochs=2, prototype_start_epoch=1, uncertainty_start_epoch=0)
            name = cfg["experiment"]["name"]
            f = folder / (name + ".yaml")
            f.write_text(yaml.safe_dump(cfg), encoding="utf8")
            log = execute("train.py", "--config", f)
            exp.require("[DONE]" in log, "Training did not finish")
            run = folder / name
            with (run / "epoch_metrics.csv").open(encoding="utf8") as handle:
                rows = list(csv.DictReader(handle))
            exp.require(len(rows) == cfg["train"]["epochs"] and
                        all(np.isfinite(float(r["train_loss"])) and float(r["train_loss"]) > 0 for r in rows),
                        "Invalid training losses")
            output = run / "score.json"
            execute("eval.py", "--config", f, "--checkpoint", run / "best_miou.pth", "--summary", output)
            result = json.loads(output.read_text(encoding="utf8"))
            best = max(rows, key=lambda r: float(r["val_miou"]))
            exp.require(result["epoch"] == int(best["epoch"]) and result["images"] == 2 and
                        len(result["matrix"]) == classes and
                        abs(exp.score(result["matrix"]) - float(best["val_miou"])*100) < 1e-5,
                        "Checkpoint scores differ")
            print("Passed", protocol, name, "training and checkpoint evaluation.")
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--upstream", type=Path)
    args = parser.parse_args()
    check_splits()
    if args.upstream:
        exercise("mekd", args.upstream)
    if args.models:
        for key in ("rotation", "loveda"):
            exercise(key, None)
