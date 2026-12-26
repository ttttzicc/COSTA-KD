"""Recalculate the paper's numerical comparisons offline with NumPy."""
from pathlib import Path
import argparse
import csv
import re
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).absolute().parents[1]
SEEDS = [42, 427, 3407]
METRICS = ["miou", "mangrove", "water", "mudflat", "built"]
FIXED = ["A0", "A3", "AE", "SCKD", "A5"]
METHODS = FIXED + ["A5b", "A5c", "Equal3", "TwoView", "MEKD", "AE_sel", "COSTA_sel", "SCKD_sel"]


def rows(path):
    with (ROOT / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, description):
    if not ok:
        raise ValueError(description)


def score(c):
    """Percentage IoU from integer totals. An absent class scores zero."""
    d = np.diagonal(c, axis1=-2, axis2=-1)
    iou = d * 100.0 / np.maximum(1, c.sum(-1) + c.sum(-2) - d)
    return np.concatenate((iou.mean(-1, keepdims=True), iou), axis=-1)


def load():
    records = defaultdict(dict)
    sizes = {}
    series = {}
    protocols = {r["split"]: int(r["scored"]) for r in rows("splits/protocol.csv")}
    require(protocols == dict(held_out=80, official_validation=1669, F1=927,
                              F2=190, F3=50, F4=40, F5=40), "Unexpected split sizes")
    for folder in ("fixed", "controls", "selected", "loveda", "uncertainty", "rotation"):
        n = 7 if folder == "loveda" else 4
        cols = [f"c{i}{j}" for i in range(n) for j in range(n)]
        rotation = folder == "rotation"
        fields = ["method", "seed", "split"] + (
            ["images"] if rotation else ["condition", "pair", "site", "group"])
        with (ROOT / "counts" / folder / "counts.csv").open(encoding="utf8", newline="") as f:
            reader = csv.DictReader(f)
            require(reader.fieldnames == fields + cols, f"Unexpected columns in {folder}")
            for r in reader:
                require(None not in r and None not in r.values(), f"Invalid row in {folder}")
                split = r["split"]
                key = (split, r["method"], int(r["seed"]), r.get("condition", "base"))
                require(series.setdefault(key, folder) == folder, f"Mixed series in {key}")
                if rotation:
                    require(split in ("F1", "F2", "F3", "F4", "F5"), "Invalid fold")
                    sizes[key] = int(r["images"])
                    require(sizes[key] == protocols[split], "Wrong fold size")
                    pair, site, group = "total", "", ""
                else:
                    pair, site, group = r["pair"], r["site"], r["group"]
                    require(re.fullmatch(r"P[0-9]{4}", pair), "Invalid pair code")
                    if split == "held_out":
                        require(site in ("S1", "S2") and re.fullmatch(r"G[1-9]", group),
                                "Invalid site or source group")
                    else:
                        require(not site and not group, "Unexpected geographic fields")
                require(pair not in records[key], f"Duplicate record in {key}")
                counts = [int(r[c]) for c in cols]
                require(min(counts) >= 0 and sum(counts) <= sizes.get(key, 1) * 1024**2,
                        f"Invalid pixel counts in {key}")
                records[key][pair] = (site, group, counts)
    arrays, checks, meta = {}, {}, {}
    for key, items in records.items():
        names = sorted(items)
        site, group, cm = zip(*(items[name] for name in names))
        split = key[0]
        n = 7 if split == "official_validation" else 4
        a = np.array(cm, dtype=np.int64).reshape(-1, n, n)
        require(a.min() >= 0, "Negative count")
        signature = (names, site, group)
        require(meta.setdefault(split, signature) == signature, f"Pairing mismatch in {key}")
        require(np.array_equal(checks.setdefault(split, a.sum(-1)), a.sum(-1)), f"Label support mismatch in {key}")
        arrays[key] = a
    runs = rows("selection/runs.csv")
    run_keys = set()
    for r in runs:
        key = (r["split"], r["method"], int(r["seed"]), "base")
        require(key in arrays and key not in run_keys and series[key] == r["series"],
                f"Invalid or duplicate selection in {key}")
        run_keys.add(key)
        a = arrays[key]
        require(sizes.get(key, len(a)) == int(r["images"]) == protocols[key[0]], "Wrong image count")
        require(abs(score(a.sum(0))[0] - float(r["eval_miou_pct"])) < 1e-7, "Score mismatch")
    require(len(run_keys) == 55 and run_keys == {k for k in arrays if k[3] == "base"},
            "Incomplete evaluation records")
    require(len(meta["development"][0]) == 240, "Development size")
    require(len(arrays) == 94, "Expected 55 runs and 39 development conditions")
    _, site, group = meta["held_out"]
    require([site.count(x) for x in ("S1", "S2")] == [40, 40], "Site sizes")
    require(len(set(group)) == len(set(zip(site, group))) == 9, "Groups must be nested within sites")
    return arrays, np.array(site), np.array(group)


def report(data, site):
    output = {}
    def save(name, value):
        output[name] = float(value)

    def series(name, vals):
        for s, x in zip(SEEDS, vals):
            save(f"{name}/{s}", x)
        save(name + "/mean", np.mean(vals))
        save(name + "/sd", np.std(vals, ddof=1))

    scores = {}
    for split, methods in [("held_out", METHODS), ("official_validation", ["A0", "COSTA"])]:
        for method in methods:
            c = np.stack([data[split, method, s, "base"] for s in SEEDS])
            prefix = f"{split}/{method}"
            total = score(c.sum(1))
            scores[split, method] = total[:, 0]
            labels = METRICS if split == "held_out" else ["miou", "background", "building", "road", "water", "barren", "forest", "agricultural"]
            for i, label in enumerate(labels):
                series(prefix + "/" + label, total[:, i])
            if split == "held_out":
                pair = []
                for st in ["S1", "S2"]:
                    values = score(c[:, site == st].sum(1))
                    for i, label in enumerate(labels):
                        series(f"{prefix}/{st}/{label}", values[:, i])
                    pair.append(values[:, 0])
                    scores[st, method] = values[:, 0]
                macro = np.mean(pair, axis=0)
                series(prefix + "/macro", macro)
                if method in FIXED:
                    series(f"table3/{method}/macro", macro)

    for a, b in [("A3", "A0"), ("AE", "A0"), ("SCKD", "A0"), ("A5", "AE")]:
        series(f"delta/held_out/{a}-{b}", scores["held_out", a] - scores["held_out", b])
    for a, b in [("A5", "A0"), ("A5", "A5b"), ("A5", "A5c"), ("A5b", "Equal3"),
                 ("COSTA_sel", "TwoView"), ("COSTA_sel", "MEKD"), ("COSTA_sel", "AE_sel"),
                 ("COSTA_sel", "SCKD_sel")]:
        for st in ("held_out", "S1", "S2"):
            series(f"delta/{st}/{a}-{b}", scores[st, a] - scores[st, b])
    series("delta/official_validation/COSTA-A0", scores["official_validation", "COSTA"] - scores["official_validation", "A0"])
    for i, label in enumerate(METRICS[1:], 1):
        support = data["held_out", "A0", 42, "base"].sum(2)[:, i - 1]
        save("presence/" + label, np.count_nonzero(support))
        save("pixels/" + label, support.sum())
        series("delta/held_out/A5-A0/" + label, [
            score(data["held_out", "A5", s, "base"].sum(0))[i] -
            score(data["held_out", "A0", s, "base"].sum(0))[i] for s in SEEDS])
    save("pixels/ignored", 80 * 1024**2 - data["held_out", "A0", 42, "base"].sum())
    rotation = []
    for method in ["A0", "COSTA"]:
        folds = np.stack([data[f"F{i}", method, 42, "base"].sum(0) for i in range(1, 6)])
        vals = score(folds)[:, 0]
        rotation.append(np.r_[vals, vals.mean(), score(folds.sum(0))[0]])
    for method, vals in zip(["A0", "COSTA", "delta"], rotation + [rotation[1] - rotation[0]]):
        for label, val in zip(["F1", "F2", "F3", "F4", "F5", "macro", "pooled"], vals):
            save(f"rotation/{method}/{label}", val)
    screen = rows("selection/screen.csv")
    require(len(screen) == 23 and all(r["seed"] == "42" and
            r["eligible"] == str(int(r["parameter"] == "lambda")) and
            r["selected"] in ("0", r["eligible"]) for r in screen), "Invalid screening records")
    for m in ["costa", "aekd", "sckd"]:
        options = [r for r in screen if r["method"] == m and r["eligible"] == "1"]
        best = max(options, key=lambda r: float(r["dev_miou_pct"]))
        require(len(options) == 3 and best["selected"] == "1" and sum(int(r["selected"]) for r in options) == 1, "Incorrect coefficient selection")
        save("lambda/" + m, best["coefficient"])
    for name in ["A0", "A5"]:
        tests = [r for r in rows("diagnostics/inference.csv") if r["method"] == name]
        for k in ("fps", "latency_ms_per_image", "peak_cuda_allocated_mib"):
            vals = [float(r[k]) for r in tests]
            save(f"inference/{name}/{k}", np.mean(vals))
            save(f"inference/{name}/{k}_sd", np.std(vals, ddof=1))
    for name in ["A3", "A5"]:
        trials = [r for r in rows("diagnostics/utilities.csv") if r["method"] == name]
        def matrix(protocol, key):
            lookup = {(int(r["batch_index"]), r["candidate"]): float(r[key])
                      for r in trials if r["protocol"] == protocol}
            return np.array([[lookup[i, c] for c in ("local", "global", "joint")] for i in range(16)])

        def rank(a):
            v = a.ravel()
            return np.array([(v < x).sum() + 0.5 * (v == x).sum() for x in v])

        require(len(trials) == 96, "Expected 16 batches with two triples of utilities")
        protocols = ("head_proxy_candidate", "full_network_candidate")
        x, y = [matrix(p, "utility") for p in protocols]
        rx, ry = [matrix(p, "route_probability") for p in protocols]
        pairs = [(0, 1), (0, 2), (1, 2)]
        metrics = {
            "spearman": np.corrcoef(rank(x), rank(y))[0, 1],
            "pearson": np.corrcoef(x.ravel(), y.ravel())[0, 1],
            "top1_agreement": (x.argmax(1) == y.argmax(1)).mean(),
            "pairwise_agreement": np.mean([np.sign(x[:, i] - x[:, j]) == np.sign(y[:, i] - y[:, j])
                                           for i, j in pairs]),
            "sign_agreement": (np.sign(x) == np.sign(y)).mean(),
            "route_l1_mean": np.abs(rx - ry).sum(1).mean(),
        }
        ref = next(r for r in rows("diagnostics/proxy.csv") if r["method"] == name)
        for k, v in metrics.items():
            require(abs(v - float(ref[k])) < 1e-7, f"Proxy mismatch for {k}")
            save(f"proxy/{name}/{k}", v)
    for method in ("A0", "A3", "A5"):
        trials = [r for r in rows("diagnostics/training.csv") if r["method"] == method]
        for k in ("compute_ms_per_micro_batch", "peak_allocated_gib"):
            vals = [float(r[k]) for r in trials]
            save(f"training/{method}/{k}", np.mean(vals))
            save(f"training/{method}/{k}_sd", np.std(vals, ddof=1))
        save(f"training/{method}/ratio", output[f"training/{method}/compute_ms_per_micro_batch"] /
             output["training/A0/compute_ms_per_micro_batch"])
    for k in ("mean_local", "mean_global", "mean_joint"):
        series("routing/" + k, [float(r[k]) for r in sorted(rows("selection/routing.csv"), key=lambda x: int(x["seed"]))])
    for method in METHODS[len(FIXED):]:
        dev = {int(r["seed"]): float(r["dev_miou_pct"]) for r in rows("selection/runs.csv")
               if r["method"] == method and r["split"] == "held_out"}
        series(f"development/{method}/recorded", [dev[s] for s in SEEDS])
    return output


def bootstrap(data, site, group, reps):
    """Paired resampling in anonymised order. All draws use common weights across methods."""
    out = {}
    fixed = np.stack([data["held_out", m, 42, "base"] for m in ("A0", "A3", "A5")])
    for tag, labels in (("patch", np.arange(len(site))), ("group", group)):
        rng = np.random.default_rng(20260814)
        units = [np.unique(labels[site == s]) for s in ("S1", "S2")]
        if tag == "patch":
            draws = np.hstack([rng.choice(u, (reps, len(u))) for u in units])
        else:
            draws = np.array([np.concatenate([rng.choice(u, len(u)) for u in units])
                              for _ in range(reps)])
        weights = np.stack([(draws == label).sum(1) for label in labels], axis=1)
        estimates = score(np.einsum("ri,mijk->mrjk", weights, fixed))
        for j, base in enumerate(("A0", "A3")):
            for k, label in enumerate(METRICS):
                out[f"{tag}_{base}_{label}"] = estimates[2, :, k] - estimates[j, :, k]
    conds, cube = perturbations(data)
    n = cube.shape[2]
    draws = np.random.default_rng(20260731).integers(0, n, (reps, n), dtype=np.int64)
    weights = np.array([np.bincount(row, minlength=n) for row in draws])
    # Iterate over conditions to limit peak memory.
    miou = np.stack([score(np.einsum("ri,mijk->mrjk", weights, cube[:, i]))[:, :, 0]
                     for i in range(len(conds))], axis=1)
    clean, mean = miou[:, 0], miou[:, 3:].mean(1)
    for k, arr in zip(("clean", "mean", "worst", "drop"), (clean, mean, miou[:, 3:].min(1), clean - mean)):
        for j, base in enumerate(("A0", "A3")):
            out[f"rgb_{base}_{k}"] = arr[2] - arr[j]
    return out


def perturbations(data):
    head = ["clean", "train_matched_brightness", "train_matched_blur"]
    conds = head + sorted({key[3] for key in data if key[0] == "development"} - set(head))
    require(len(conds) == 13, "Expected 13 conditions")
    return conds, np.array([[data["development", m, 42, c] for c in conds] for m in ("A0", "A3", "A5")])


def calculate(reps=0):
    data, site, group = load()
    out = report(data, site)
    conds, cube = perturbations(data)
    for m, raw in zip(("A0", "A3", "A5"), cube):
        miou = score(raw.sum(1))[:, 0]
        for name, val in zip(conds, miou):
            out[f"rgb/{m}/{name}"] = val
        out[f"rgb/{m}/mean"] = miou[3:].mean()
        out[f"rgb/{m}/worst"] = miou[3:].min()
        out[f"rgb/{m}/drop"] = miou[0] - miou[3:].mean()
    archive = rows("counts/uncertainty/sorted_differences.csv")
    require(len(archive) == 10000 and len(archive[0]) == 28, "Incomplete bootstrap summaries")
    for metric in archive[0]:
        v = np.array([float(row[metric]) for row in archive])
        require(np.all(np.diff(v) >= 0), "Unsorted marginal distribution")
        out["archive/" + metric + "/low"], out["archive/" + metric + "/high"] = np.percentile(v, [2.5, 97.5])
    if reps:
        for metric, v in bootstrap(data, site, group, reps).items():
            out["repeat/" + metric + "/low"], out["repeat/" + metric + "/high"] = np.percentile(v, [2.5, 97.5])
    return out


def fixed_summary(out):
    """Format only after all within-seed differences and sample SDs are computed."""
    print("Fixed UAV test: mIoU (%) and paired differences (percentage points)")
    print(f"{'Method':<10} {'Measure':<12} {'42':>8} {'427':>8} {'3407':>8} {'Mean':>8} {'SD':>8}")
    def row(method, label, prefix):
        fields = [out[f"{prefix}/{key}"] for key in [*SEEDS, "mean", "sd"]]
        print(f"{method:<10} {label:<12} " + " ".join(f"{x:8.2f}" for x in fields))

    for m in FIXED:
        for st in ("S1", "S2"):
            row(m, st, f"held_out/{m}/{st}/miou")
        row(m, "Macro", f"table3/{m}/macro")
        row(m, "Pooled", f"held_out/{m}/miou")
    for pair in ["A3-A0", "AE-A0", "SCKD-A0", "A5-A0", "A5-AE"]:
        row(pair, "Pooled", f"delta/held_out/{pair}")
    for st in ("S1", "S2"):
        row("A5-A0", st, f"delta/{st}/A5-A0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Draw 10,000 new paired replicates in public order")
    parser.add_argument("--all", action="store_true", help="Print each score and interval endpoint")
    parser.add_argument("--fixed-summary", action="store_true", help="Show fixed UAV test scores and paired differences")
    args = parser.parse_args()
    out = calculate(10000 if args.bootstrap else 0)
    reference = rows("expected/metrics.csv")
    expected = {r["metric"]: float(r["value"]) for r in reference}
    require(len(reference) == len(expected), "Duplicate regression value")
    checked = {k: x for k, x in out.items() if not k.startswith("repeat/")}
    require(checked.keys() == expected.keys(), "Metric names changed")
    for k, v in checked.items():
        require(abs(v - expected[k]) < 1e-7, f"Score mismatch for {k}")
    print(f"Verified {len(checked)} values from 55 evaluation runs and 39 perturbation conditions across models.")
    if args.fixed_summary:
        fixed_summary(out)
        if not (args.all or args.bootstrap):
            return
    for k in sorted(out):
        if args.all or k.startswith("repeat/") or k in [
            "held_out/A0/miou/mean", "held_out/A5/miou/mean", "delta/held_out/A5-A0/mean",
            "delta/held_out/A5-A5b/mean", "delta/held_out/A5-A5c/mean",
            "delta/official_validation/COSTA-A0/mean", "rotation/delta/macro", "rotation/delta/pooled",
            "held_out/A0/macro/3407", "held_out/A5/macro/427"]:
            print(f"{k:50} {out[k]:12.8f}")


if __name__ == "__main__":
    main()
