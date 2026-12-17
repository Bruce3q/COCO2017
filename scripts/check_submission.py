"""Check the archived experiments and print the four seed-42 COCO results without loading PyTorch."""
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
COMMIT = "579d9c5e51fb40c7e70dce5a8a9417a33a1d52c6"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    manifests = {}
    for part, count in (("train", 118287), ("val", 5000)):
        path = ROOT / f"provenance/manifests/{part}2017.txt"
        items = path.read_text(encoding="utf-8").splitlines()
        require(len(items) == len(set(items)) == count, f"Bad {part} manifest")
        manifests[part + "_manifest_sha256"] = digest(path)

    table = rows(ROOT / "experiments/experiment_records.csv")
    expected = {f"E{i}-s42" for i in range(4)}
    require(len(table) == len(expected) and {r["experiment"] for r in table} == expected, "Unexpected run IDs")
    evaluated = {}
    for row in table:
        key = row["experiment"]
        train, test = (ROOT / row[field] for field in ("training_dir", "evaluation_dir"))
        meta = read_json(train / "experiment.json")
        result = read_json(test / "metrics.json")
        require(row["source_commit"] == meta["source_commit"] == COMMIT, f"{key}: source commit")
        require(all(row[k] == meta[k] == v for k, v in manifests.items()), f"{key}: manifests")
        require(meta["train_count"] == int(row["train_count"]) == 118287, f"{key}: train count")
        require(meta["val_count"] == int(row["val_count"]) == result["image_count"] == 5000, f"{key}: val count")
        require(row["gpu"] == meta["gpu"] and row["id"] == meta["id"], f"{key}: metadata")
        require(row["checkpoint_sha256"] == digest(ROOT / row["checkpoint_path"]) == result["weights_sha256"],
                f"{key}: checkpoint hash")
        require(key == f"{meta['id']}-s{meta['seed']}", f"{key}: ID")
        config = (ROOT / row["config_path"]).read_text(encoding="utf-8-sig")
        for field in ("seed", "close_mosaic", "scale"):
            value = re.search(rf"^{field}: (\S+)", config, re.MULTILINE)
            require(value and Decimal(value[1]) == Decimal(row[field]) == Decimal(str(meta[field])), f"{key}: {field}")
        history = rows(train / "results.csv")
        require([int(r["epoch"]) for r in history] == list(range(1, 31)) and row["epochs"] == "30", f"{key}: epochs")
        times = [Decimal(r["time"]) for r in history]
        elapsed = times[-1] + sum(a for a, b in zip(times, times[1:]) if b < a)
        require(elapsed == Decimal(row["training_seconds"]), f"{key}: elapsed time")
        values = result["metrics_percent"]
        require(all(values[m] == float(row[m]) for m in METRICS), f"{key}: metrics")
        require(re.search(r"^\s*all\s+5000\s+", (test / "validation.log").read_text(encoding="utf-8-sig"),
                          re.MULTILINE), f"{key}: validation log")
        evaluated[key] = values

    official = read_json(ROOT / "experiments/official/metrics.json")
    require(official["weights_sha256"] == digest(ROOT / "weights/yolo11n.pt"), "Official checkpoint hash")
    history = read_json(ROOT / "experiments/retests/fullval_retest_summary.json")
    require(history["completed"] == history["total"] == len(expected), "Retest count")
    require({f"{r['case']}-s{r['seed']}" for r in history["runs"]} == expected, "Retest cases")
    for run in history["runs"]:
        key = f"{run['case']}-s{run['seed']}"
        require(read_json(ROOT / run["metrics_file"])["metrics_percent"] == evaluated[key] == run["metrics_percent"],
                f"{key}: historical retest")
    comparison = read_json(ROOT / "experiments/retests/retest_comparison.json")
    require({run["id"] for run in comparison["runs"]} == expected, "PPT retest cases")
    require(comparison["metric_comparisons"] == len(table) * len(METRICS), "Retest metric count")
    for run in comparison["runs"]:
        key = run["id"]
        require(run["original_percent"] == evaluated[key], f"{key}: original values")
        for metric in METRICS:
            delta = round(run["retest_percent"][metric] - evaluated[key][metric], 6)
            require(delta == run["difference_pp"][metric], f"{key}: retest {metric}")
    summary = read_json(ROOT / "results/ablation_summary.json")
    require({f"{r['id']}-s{r['seed']}" for r in summary["runs"]} == expected, "Summary cases")
    for pair, effects in summary["effects_pp"].items():
        case, control = pair.split("-")
        for metric in METRICS:
            change = evaluated[case + "-s42"][metric] - evaluated[control + "-s42"][metric]
            require(round(change, 6) == effects[metric], f"{pair}: {metric}")
    epochs = sum(int(row["epochs"]) for row in table)
    print(f"OK: {len(table)} runs, {epochs} epochs, {len(table)*len(METRICS)} recorded metrics, "
          f"{len(table)+1} checkpoints, {len(manifests)} manifests.")
    return evaluated


def summarize(values):
    """Report COCOeval percentages and absolute differences from E0 in percentage points."""
    print("Seed 42. COCOeval in percent, AP change vs E0 in percentage points.")
    for name, metrics in sorted(values.items()):
        change = metrics["AP"] - values["E0-s42"]["AP"]
        print(name, "  ".join(f"{m} {metrics[m]:.2f}" for m in METRICS), f"  AP change {change:+.2f}")


if __name__ == "__main__":
    summarize(check())
