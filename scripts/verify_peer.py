"""Run the same COCO evaluation on one or more supplied YOLO11n checkpoints."""

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig
import tempfile
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reproduce_yolo11n import ANNOTATIONS, DATASET, DOWNLOADS, METRIC_NAMES, coco_images, prepare


ARCHIVES = {
    "val2017.zip": "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
    "annotations_trainval2017.zip": "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
}
ANNOTATION_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def setup_local_config():
    cache = ROOT / "Ultralytics" / "matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT)
    os.environ["MPLCONFIGDIR"] = str(cache)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["PYTHONUTF8"] = "1"


def validation_data():
    import yaml

    config_path = DATASET / "coco_val2017.yaml"
    manifest_path = DATASET / "val2017.txt"
    ready = all(path.is_file() for path in (config_path, manifest_path, ANNOTATIONS))
    if ready:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        ready = Path(config["path"]).resolve() == DATASET.resolve() and config["val"] == "val2017.txt"
    if not ready:
        for name, expected in ARCHIVES.items():
            archive = DOWNLOADS / name
            if not archive.is_file():
                raise FileNotFoundError(f"Place the official archive at {archive}. See README.md.")
            if digest(archive) != expected:
                raise ValueError(f"SHA-256 mismatch for {archive}")
        prepare()

    if digest(ANNOTATIONS) != ANNOTATION_SHA:
        raise ValueError(f"Expected the official COCO val2017 annotations at {ANNOTATIONS}")
    images = coco_images(read_json(ANNOTATIONS), "val2017")
    expected = [f"./images/val2017/{item['file_name']}" for item in images.values()]
    listed = manifest_path.read_text(encoding="utf-8").splitlines()
    if len(listed) != len(expected) or set(listed) != set(expected):
        raise ValueError("val2017 image manifest differs from the official 5,000-image split")
    for entry in expected:
        image = DATASET / entry
        label = DATASET / "labels" / "val2017" / image.with_suffix(".txt").name
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing validation image or label: {image} / {label}")
    canonical = ("\n".join(sorted(expected)) + "\n").encode("ascii")
    return config_path, hashlib.sha256(canonical).hexdigest()


def execution_device(requested):
    import torch
    from torchvision.ops import nms

    device = "0" if requested == "auto" and torch.cuda.is_available() else requested
    if device in {"auto", "cpu"}:
        return "cpu", platform.processor() or platform.machine(), None
    index = int(device)
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable. Check PyTorch or select --device cpu.")
    cuda_device = torch.device("cuda", index)
    try:
        layer = torch.nn.Conv2d(3, 8, 3, padding=1).to(cuda_device)
        with torch.inference_mode():
            result = layer(torch.rand(1, 3, 32, 32, device=cuda_device))
            if not torch.isfinite(result).all().item():
                raise RuntimeError("CUDA convolution produced nonfinite results")
            boxes = torch.tensor([[0, 0, 4, 4]], device=cuda_device, dtype=torch.float32)
            scores = torch.tensor([0.9], device=cuda_device)
            if nms(boxes, scores, 0.7).tolist() != [0]:
                raise RuntimeError("Torchvision CUDA NMS check failed")
    except RuntimeError as error:
        raise RuntimeError("CUDA kernel check failed. Check wheel compatibility or use --device cpu.") from error
    return device, torch.cuda.get_device_name(index), torch.version.cuda


def logged_call(arguments, log):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(arguments, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-10:])
        raise RuntimeError(f"Command failed. See {log}\n{tail}")


def evaluate(item, run_dir, yolo, configuration, device, batch, workers):
    checkpoint = ROOT / item["checkpoint"]
    if digest(checkpoint) != item["checkpoint_sha256"]:
        raise ValueError(f"Wrong checkpoint SHA-256: {checkpoint}")
    case_dir = run_dir / item["experiment"]
    case_dir.mkdir()
    started = time.monotonic()
    validation_log = case_dir / "validation.log"
    logged_call([
        str(yolo), "detect", "val", f"model={checkpoint}", f"data={configuration}",
        "split=val", f"device={device}", "imgsz=640", f"batch={batch}", f"workers={workers}",
        "half=False", "conf=0.001", "iou=0.7", "max_det=300", "augment=False",
        "save_json=True", "plots=False", f"project={run_dir}", f"name={item['experiment']}", "exist_ok=True",
    ], validation_log)
    validation_log_text = validation_log.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"^\s*all\s+5000\s+", validation_log_text, flags=re.MULTILINE):
        raise ValueError(f"Ultralytics did not process all 5,000 images: {validation_log}")
    logged_call([
        sys.executable, str(ROOT / "src" / "reproduce_yolo11n.py"), "score", str(case_dir),
        "--checkpoint", str(checkpoint),
    ], case_dir / "cocoeval.log")
    measured = read_json(case_dir / "metrics.json")
    if measured["image_count"] != 5000 or measured["weights_sha256"] != item["checkpoint_sha256"]:
        raise ValueError(f"COCOeval metadata does not match {item['experiment']}")
    values = measured["metrics_percent"]
    differences = {name: round(values[name] - item["reference_percent"][name], 6) for name in METRIC_NAMES}
    return {
        **item,
        "image_count": measured["image_count"],
        "metrics_percent": values,
        "difference_from_reference_pp": differences,
        "evaluation_seconds": round(time.monotonic() - started, 2),
        "metrics_file": (case_dir / "metrics.json").relative_to(run_dir).as_posix(),
        "validation_log": validation_log.relative_to(run_dir).as_posix(),
        "cocoeval_log": (case_dir / "cocoeval.log").relative_to(run_dir).as_posix(),
    }


def read_reference():
    """Use the same experiment index as the training and offline validation scripts."""
    with (ROOT / "experiments" / "experiment_records.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [
            {
                "experiment": row["experiment"], "case": row["id"], "seed": int(row["seed"]),
                "checkpoint": row["checkpoint_path"], "checkpoint_sha256": row["checkpoint_sha256"],
                "source_commit": row["source_commit"],
                "reference_percent": {k: float(row[k]) for k in METRIC_NAMES},
            }
            for row in csv.DictReader(stream) if int(row["seed"]) == 42
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("E0", "E1", "E2", "E3"))
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or an NVIDIA GPU index such as 0")
    parser.add_argument("--operator", help="Name or initials supplied by the person running the evaluation")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not (args.device in {"auto", "cpu"} or args.device.isascii() and args.device.isdecimal()):
        parser.error("--device must be auto, cpu, or a nonnegative CUDA device index")
    if args.batch < 1 or args.workers < 0:
        parser.error("--batch must be positive and --workers must be nonnegative")
    reference = read_reference()
    selected = [
        item for item in reference
        if (args.case is None or item["case"] == args.case) and item["seed"] == args.seed
    ]
    if not selected:
        parser.error("No supplied checkpoint matches the selected case and seed")

    setup_local_config()
    yolo = Path(sysconfig.get_path("scripts")) / ("yolo.exe" if os.name == "nt" else "yolo")
    if not yolo.is_file():
        raise FileNotFoundError(f"Install the package dependencies in this Python environment: {yolo}")
    device, accelerator, cuda = execution_device(args.device)
    configuration, manifest_sha = validation_data()
    runs = ROOT / "reproduction_runs"
    runs.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=runs))
    summary = {
        "operator": args.operator,
        "started_at": datetime.now().astimezone().isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": device,
            "accelerator": accelerator,
            "cuda_wheel": cuda,
            **{name: version(name) for name in ("torch", "torchvision", "ultralytics", "pycocotools", "faster-coco-eval")},
        },
        "data": {"split": "COCO 2017 val", "image_count": 5000, "annotation_sha256": ANNOTATION_SHA,
                 "canonical_manifest_sha256": manifest_sha},
        "validation": {"imgsz": 640, "batch": args.batch, "workers_requested": args.workers, "half": False,
                       "confidence": 0.001, "nms_iou": 0.7, "max_det": 300, "augment": False},
        "requested_experiments": [item["experiment"] for item in selected],
        "runs": [],
    }
    print(f"Full val2017 evaluation on {accelerator}: {run_dir}", flush=True)
    summary_path = run_dir / "summary.json"
    write_json(summary_path, summary)
    for item in selected:
        print(f"Testing {item['experiment']} on 5,000 images", flush=True)
        result = evaluate(item, run_dir, yolo, configuration, device, args.batch, args.workers)
        summary["runs"].append(result)
        write_json(summary_path, summary)
        print(f"AP={result['metrics_percent']['AP']:.6f}, AP_S={result['metrics_percent']['AP_S']:.6f}", flush=True)
    summary["completed_at"] = datetime.now().astimezone().isoformat()
    write_json(summary_path, summary)
    print(summary_path)


if __name__ == "__main__":
    main()
