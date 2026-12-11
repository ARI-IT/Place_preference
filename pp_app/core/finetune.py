"""Step 2 - Fine-tune a YOLO model on the organised dataset.

Refactored from ``fineTune_yolo.py``. Output layout (unchanged)::

    <output dir>/yolo_<YYYY-mm-dd-HH-MM-SS>/
        model.pt                fine-tuned model (use this in steps 3 and 4)
        val_performance.csv     metrics on the validation set
        test_performance.csv    metrics on the test set (only if a test set was given)
        metadata.csv
        training/               Ultralytics training run (plots, weights, ...)
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from .common import StopRequested, model_display_name, resolve_model_path


@dataclass
class FinetuneConfig:
    model: str                  # .pt file, folder with model.pt, or e.g. "yolo11n.pt"
    data_dir: str               # organised dataset (contains data.yaml)
    output_dir: str
    epochs: int = 10
    dataset_name: str = ""      # defaults to the dataset folder name
    test_yaml: str = ""         # optional data.yaml of the held-out test set
    imgsz: int = 640
    workers: int = 2
    patience: int = 5
    device: str = ""            # "" = Ultralytics picks (GPU if available)


def _metrics_row(metrics) -> dict:
    return {"mAP50-95": metrics.box.map, "mAP50": metrics.box.map50, "mAP75": metrics.box.map75,
            "mean recall": metrics.box.mr, "mean precision": metrics.box.mp}


def _write_csv(path: Path, row: dict) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)


def class_names_in_dataset(data_dir: Path) -> list[str]:
    with open(data_dir / "data.yaml", encoding="utf-8") as fh:
        id_to_name = yaml.safe_load(fh)["names"]
    ids = set()
    labels = data_dir / "labels"
    for subset in labels.iterdir() if labels.is_dir() else []:
        if subset.is_dir():
            for f in subset.glob("*.txt"):
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.split():
                        ids.add(int(line.split()[0]))
    return [id_to_name[i] for i in sorted(ids)]


def finetune(cfg: FinetuneConfig, log=print, progress=None, stop_event=None) -> Path:
    """Train, validate and save. Returns the output folder."""
    from ultralytics import YOLO  # heavy import, keep lazy

    start = time.time()
    data_dir = Path(cfg.data_dir)
    if not (data_dir / "data.yaml").is_file():
        raise FileNotFoundError(f"No data.yaml in {data_dir}. Run step 1 first.")
    model_path = resolve_model_path(cfg.model)

    model_id = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    out = Path(cfg.output_dir) / f"yolo_{model_id}"
    out.mkdir(parents=True, exist_ok=True)

    log("Class names in training dataset:")
    for name in class_names_in_dataset(data_dir):
        log(f"  {name}")

    log(f"\nLoading model {model_path} ...")
    model = YOLO(str(model_path))

    def _on_batch_end(trainer):
        if stop_event is not None and stop_event.is_set():
            raise StopRequested()

    def _on_epoch_end(trainer):
        if progress:
            progress(trainer.epoch + 1, cfg.epochs)

    model.add_callback("on_train_batch_end", _on_batch_end)
    model.add_callback("on_train_epoch_end", _on_epoch_end)

    log("\nStarting to train...\n")
    train_kwargs = dict(data=str(data_dir / "data.yaml"), epochs=cfg.epochs, imgsz=cfg.imgsz,
                        workers=cfg.workers, patience=cfg.patience,
                        project=str(out), name="training", exist_ok=True)
    if cfg.device:
        train_kwargs["device"] = cfg.device
    model.train(**train_kwargs)
    log("\nFinished training.")

    model.save(out / "model.pt")
    log(f"Model saved: {out / 'model.pt'}")

    log("\nValidating...\n")
    metrics = model.val(data=str(data_dir / "data.yaml"), imgsz=cfg.imgsz, workers=cfg.workers,
                        project=str(out), name="validation", exist_ok=True)
    _write_csv(out / "val_performance.csv", _metrics_row(metrics))
    log("Validation metrics saved.")

    if cfg.test_yaml:
        log("\nEvaluating on the test set...\n")
        metrics = model.val(data=cfg.test_yaml, imgsz=cfg.imgsz, workers=cfg.workers,
                            project=str(out), name="test", exist_ok=True)
        _write_csv(out / "test_performance.csv", _metrics_row(metrics))
        log("Test metrics saved.")

    _write_csv(out / "metadata.csv", {
        "model_id": model_id,
        "loaded_model": model_display_name(model_path),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": Path(cfg.dataset_name).name if cfg.dataset_name else data_dir.name,
        "epochs": cfg.epochs,
    })
    log(f"\nDone in {time.time() - start:.1f} s. Output folder: {out}")
    return out


def find_test_yaml(data_dir: str, test_location: str) -> str:
    """Helper for the GUI: the test set created in step 1 for this dataset, if any."""
    p = os.path.join(test_location, os.path.basename(os.path.normpath(data_dir)), "data.yaml")
    return p if os.path.isfile(p) else ""
