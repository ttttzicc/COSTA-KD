"""Build private runs, train and score the three additional protocols."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

ROOT = Path(__file__).absolute().parents[1]
SITES = ("F1", "F2", "F3", "F4", "F5")
SEEDS = (42, 427, 3407)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pairs(file):
    result = []
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            fields = line.split()
            require(len(fields) == 2, "Expected two whitespace-separated paths")
            result.append(tuple(fields))
    return result


def validate(parts, sizes):
    used = set()
    require(tuple(len(parts[k]) for k in ("train", "dev", "test")) == sizes,
            "Unexpected cohort sizes")
    for records in parts.values():
        for image, mask in records:
            for name in (image, mask):
                path = (ROOT / name).resolve(strict=True)
                require(path.is_file() and path not in used, "Duplicate or missing input")
                used.add(path)


def catalog_rows(file):
    catalog = []
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            fields = line.split()
            require(len(fields) == 3 and fields[0] in SITES, "Expected site, image and mask")
            catalog.append(tuple(fields))
    return catalog


def folds(catalog):
    # Filter the ordered private catalogue. Concatenating sites can reorder interleaved patches.
    for i, held_out in enumerate(SITES):
        development = SITES[(i + 1) % 5]
        parts = {"train": [], "dev": [], "test": []}
        for site, image, mask in catalog:
            role = "test" if site == held_out else "dev" if site == development else "train"
            parts[role].append((image, mask))
        yield held_out, parts


def loveda(train, validation):
    strata = {"rural": [], "urban": []}
    for pair in train:
        path = Path(pair[0])
        domains = [part.lower() for part in path.parts if part.lower() in strata]
        require(len(domains) == 1, "Expected a single Rural or Urban directory")
        strata[domains[0]].append(pair)
    parts = {"train": [], "dev": [], "test": list(validation)}
    for domain, group in strata.items():
        def key(pair):
            token = "20261109:" + domain + ":" + Path(pair[0]).name
            return hashlib.sha256(token.encode()).hexdigest()
        require(len(group) >= 2 and len({key(p) for p in group}) == len(group),
                "Missing stratum or duplicate tile name")
        ordered = sorted(group, key=key)
        n = max(1, min(len(group) - 1, round(0.2 * len(group))))
        parts["dev"].extend(ordered[:n])
        parts["train"].extend(ordered[n:])
    return parts


def cohorts(protocol):
    folder = ROOT / "manifests"
    if protocol == "rotation":
        catalog = catalog_rows(folder / "rotation.tsv")
        for i, (name, part) in enumerate(folds(catalog)):
            sizes = [(130, 190, 927), (1007, 50, 190), (1157, 40, 50),
                     (1167, 40, 40), (280, 927, 40)][i]
            validate(part, sizes)
            yield name, part
    elif protocol == "loveda":
        parts = loveda(pairs(folder / "loveda_train.txt"), pairs(folder / "loveda_val.txt"))
        validate(parts, (2018, 504, 1669))
        yield "official_validation", parts
    else:
        parts = dict(train=pairs(folder / "train.txt"), dev=pairs(folder / "development.txt"),
                     test=pairs(folder / "test.txt"))
        validate(parts, (927, 240, 80))
        yield "held_out", parts


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf8"))


def jobs(protocol):
    if protocol == "mekd":
        return [("MEKD", seed) for seed in SEEDS]
    seeds = (42,) if protocol == "rotation" else SEEDS
    return [("local", 42), ("global_teacher", 42)] + [
        (method, seed) for seed in seeds for method in ("A0", "COSTA")]


def configure(protocol, folder, method, seed, upstream=None):
    teacher = method in ("local", "global_teacher")
    stem = {"COSTA": "A5", "MEKD": "A0"}.get(method, method)
    cfg = read_yaml(ROOT / "configs" / (stem + ".yaml"))
    if teacher and protocol == "loveda":
        stem = "loveda_local" if method == "local" else "loveda_global"
        cfg.update(read_yaml(ROOT / "configs" / (stem + ".yaml")))
    if protocol == "rotation" and teacher:
        cfg["dataloader"].update(batch_size=2, num_workers=2)
    if method == "MEKD":
        cfg.update(read_yaml(ROOT / "selection/MEKD.yaml"))
        cfg["loss"] = {"name": "matched_mekd"}
        cfg["mekd_source"] = str(upstream)
    if method == "COSTA":
        cfg.update(read_yaml(ROOT / "selection" / (protocol + ".yaml")))
        cfg["teacher"].update(use_calibration=False, temperature_path="")
        for key, role in (("local", "local"), ("global", "global_teacher")):
            name = role + "_42"
            cfg["teacher"][key + "_config"] = str(folder / (name + ".yaml"))
            cfg["teacher"][key + "_ckpt"] = str(folder / name / "best_miou.pth")
    name = f"{method}_{seed}"
    labels = "labels_loveda.yaml" if protocol == "loveda" else "labels.yaml"
    cfg["dataset"].update(train_split=str(folder / "train.txt"), val_split=str(folder / "dev.txt"),
                          label_mapping_config=str(ROOT / "configs" / labels))
    cfg["experiment"].update(seed=seed, name=name)
    cfg["checkpoint"].update(dir=str(folder), fail_if_exists=True)
    cfg["logging"]["dir"] = str(folder / name / "logs")
    return cfg


def prepare(protocol, directory, upstream):
    if protocol == "mekd":
        require(upstream is not None, "Pass --upstream with the trusted MEKD source directory")
        sys.path.insert(0, str(ROOT))
        from src.engine.matched_mekd import check_source
        upstream = upstream.resolve(strict=True)
        check_source(upstream)
    groups = list(cohorts(protocol))
    directory.mkdir(parents=True, exist_ok=False)
    for name, parts in groups:
        folder = directory / name
        folder.mkdir()
        for role, records in parts.items():
            (folder / (role + ".txt")).write_text(
                "".join(f"{a}\t{b}\n" for a, b in records), encoding="utf8")
        for method, seed in jobs(protocol):
            cfg = configure(protocol, folder, method, seed, upstream)
            (folder / f"{method}_{seed}.yaml").write_text(
                yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
        print(name, {k: len(v) for k, v in parts.items()})
    (directory / "plan.json").write_text(json.dumps(
        {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in directory.glob("*/*") if p.is_file()}, indent=2), encoding="utf8")


def score(matrix):
    n = len(matrix)
    return 100 * statistics.mean(
        matrix[i][i] / max(1, sum(matrix[i]) + sum(row[i] for row in matrix) - matrix[i][i])
        for i in range(n))


def summary(protocol, results):
    if protocol == "rotation":
        values = {}
        for method in ("A0", "COSTA"):
            folds_cm = [results[fold, method, 42] for fold in SITES]
            pooled = [[sum(c[i][j] for c in folds_cm) for j in range(4)] for i in range(4)]
            values[method] = [statistics.mean(map(score, folds_cm)), score(pooled)]
        print("Equal-site and pooled mIoU (%)", values)
        print("COSTA minus A0 (pp)", [x-y for x, y in zip(values["COSTA"], values["A0"])])
    else:
        names = ["MEKD"] if protocol == "mekd" else ["A0", "COSTA"]
        split = "held_out" if protocol == "mekd" else "official_validation"
        scores = {m: [score(results[split, m, seed]) for seed in SEEDS] for m in names}
        if len(names) == 2:
            scores["COSTA minus A0 (pp)"] = [x-y for x, y in zip(scores["COSTA"], scores["A0"])]
        for key, values in scores.items():
            print(key, "mean and sample SD", statistics.mean(values), statistics.stdev(values))


def execute(protocol, directory, action, fold=None):
    plan = json.loads((directory / "plan.json").read_text(encoding="utf8"))
    splits = SITES if protocol == "rotation" else (
        "held_out" if protocol == "mekd" else "official_validation",)
    results = {}
    for split in splits:
        if fold and split != fold:
            continue
        folder = directory / split
        def unchanged(file):
            require(hashlib.sha256(file.read_bytes()).hexdigest() == plan[str(file.relative_to(directory))],
                    "Prepared input changed. Prepare a fresh run.")
        for role in ("train", "dev", "test"):
            unchanged(folder / (role + ".txt"))
        for method, seed in jobs(protocol):
            name = f"{method}_{seed}"
            cfg = folder / (name + ".yaml")
            unchanged(cfg)
            run = folder / name
            checkpoint = run / "best_miou.pth"
            done = run / "finished.txt"
            if action == "train" and not done.exists():
                subprocess.run([sys.executable, "-B", str(ROOT / "tools/train.py"),
                                "--config", str(cfg)], check=True, cwd=ROOT)
                require(checkpoint.is_file(), "No selected checkpoint")
                done.write_text(plan[str(cfg.relative_to(directory))], encoding="ascii")
            require(done.read_text(encoding="ascii") == plan[str(cfg.relative_to(directory))]
                    and checkpoint.is_file(), "Missing or inconsistent completed run")
            if action != "evaluate" or method in ("local", "global_teacher"):
                continue
            output = run / "evaluation.json"
            if not output.exists():
                subprocess.run([sys.executable, "-B", str(ROOT / "tools/eval.py"),
                                "--config", str(cfg), "--checkpoint", str(checkpoint),
                                "--split", str(folder / "test.txt"), "--summary", str(output)],
                               check=True, cwd=ROOT)
            record = json.loads(output.read_text(encoding="utf8"))
            matrix = record["matrix"]
            require(record["images"] == len(pairs(folder / "test.txt")), "Incomplete evaluation")
            if method == "COSTA":
                require(list(map(sum, matrix)) == list(map(sum, results[split, "A0", seed])),
                        "Reference support changed across methods")
            results[split, method, seed] = matrix
            print(split, method, seed, "epoch", record["epoch"], "mIoU (%)", score(matrix))
    if results and not fold:
        summary(protocol, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=("mekd", "rotation", "loveda"))
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--fold", choices=SITES)
    parser.add_argument("--run", default="main", help="New run label within the private output tree")
    args = parser.parse_args()
    require(args.run.isalnum(), "Use an alphanumeric run label")
    require(not args.fold or (args.protocol == "rotation" and args.action != "prepare"),
            "Fold selection is available for rotation training and evaluation")
    directory = ROOT / "weights" / args.protocol / args.run
    if args.action == "prepare":
        prepare(args.protocol, directory, args.upstream)
    else:
        execute(args.protocol, directory, args.action, args.fold)
