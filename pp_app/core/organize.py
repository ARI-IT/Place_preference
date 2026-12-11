"""Step 1 - Convert a CVAT export ("Ultralytics YOLO Detection 1.0") into the
folder structure needed to fine-tune YOLO.

Refactored from ``organize_CVAT_to_YOLO.py``. The split logic is unchanged, so
with the same seed the same files end up in train / val / test as with the
original script.

Expected input (as downloaded from CVAT)::

    <images folder>/            image1.png, image2.png, ...
    <CVAT dataset folder>/
        labels/train/           image1.txt, image2.txt, ...
        data.yaml
        train.txt

The dataset folder is re-organised IN PLACE::

    <CVAT dataset folder>/
        images/train, images/val
        labels/train, labels/val
        data.yaml               (rewritten for YOLO training)

If a test set is split off it goes to ``<test location>/<dataset name>/`` with
``images/val``, ``labels/val`` and its own ``data.yaml`` (so it can be used to
evaluate a fine-tuned model).
"""

from __future__ import annotations

import os
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import yaml

from .common import check_stop

Log = Callable[[str], None]


@dataclass
class OrganizeConfig:
    data_location: str              # CVAT dataset folder (contains labels/, data.yaml, train.txt)
    images_location: str            # folder with the image files
    test_location: str = "test_sets"
    split_test: bool = True
    split_val: bool = True
    test_size: float = 0.2
    val_size: float = 0.1
    group_individuals: bool = False  # keep per-individual balance (individual = part before first "_")
    remove_traintxt: bool = True
    seed: int | None = None


def _label_name(image_name: str) -> str:
    return os.path.splitext(image_name)[0] + ".txt"


def group_files_by_individual(files: list[str]) -> dict[str, list[str]]:
    """Group file names by individual (the part before the first underscore)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for f in files:
        groups[f.split("_")[0]].append(f)
    return groups


def _split_off(files, fraction, group_individuals, seed, label_src_dir, label_dst_dir, what, log):
    """Randomly move ``fraction`` of ``files`` (at least one per group) to another split.

    Returns ``(remaining, split_off)``. Label files are *moved*; images are
    copied later. Uses the same random sequence as the original script."""
    rng = random.Random(seed)
    groups = group_files_by_individual(files) if group_individuals else {"all-samples": files}
    remaining, chosen_all = [], []

    log(f"\nSplitting off {what} set ({len(files)} candidate files)...")
    for individual, group in groups.items():
        n = min(len(group), max(1, int(len(group) * fraction)))
        chosen = set(rng.sample(group, n))
        log(f"  {individual}: {n} of {len(group)} files -> {what}")
        for f in group:
            if f in chosen:
                chosen_all.append(f)
                src = os.path.join(label_src_dir, _label_name(f))
                if os.path.exists(src):
                    shutil.move(src, os.path.join(label_dst_dir, _label_name(f)))
                else:
                    log(f"  note: no label file for {f} (image without detections)")
            else:
                remaining.append(f)
    log(f"Total {what} files: {len(chosen_all)}")
    return remaining, chosen_all


def _write_yaml(path, names, root, train, val):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump({"names": names, "path": os.path.abspath(root), "train": train, "val": val},
                  fh, default_flow_style=False)


def validate(cfg: OrganizeConfig) -> list[str]:
    """Return the image file names listed in train.txt after checking that
    everything the conversion needs exists. Raises ValueError otherwise.

    Nothing is modified here - this runs before any file is moved so a bad
    input cannot leave the dataset half-converted."""
    d = cfg.data_location
    problems = []
    if not os.path.isdir(d):
        raise ValueError(f"Dataset folder does not exist: {d}")
    for required in ("train.txt", "data.yaml"):
        if not os.path.isfile(os.path.join(d, required)):
            problems.append(f"'{required}' is missing in {d}")
    if not os.path.isdir(os.path.join(d, "labels", "train")):
        problems.append(f"'labels/train' folder is missing in {d}")
    if os.path.isdir(os.path.join(d, "images", "train")) or os.path.isdir(os.path.join(d, "labels", "val")):
        problems.append("This dataset seems to be converted already (images/train or labels/val exists).")
    if not os.path.isdir(cfg.images_location):
        problems.append(f"Images folder does not exist: {cfg.images_location}")
    if cfg.split_test and not 0 < cfg.test_size < 1:
        problems.append("Test fraction must be between 0 and 1.")
    if cfg.split_val and not 0 < cfg.val_size < 1:
        problems.append("Validation fraction must be between 0 and 1.")
    if cfg.split_test and cfg.split_val and cfg.test_size + cfg.val_size >= 1:
        problems.append("Test + validation fractions must be smaller than 1.")
    if problems:
        raise ValueError("\n".join(problems))

    with open(os.path.join(d, "train.txt"), encoding="utf-8") as fh:
        # CVAT writes paths like data/images/train/xyz.png; keep only the file name.
        files = [os.path.basename(line.strip().replace("\\", "/")) for line in fh if line.strip()]
    if not files:
        raise ValueError("train.txt is empty.")

    missing = [f for f in files if not os.path.isfile(os.path.join(cfg.images_location, f))]
    if missing:
        preview = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise ValueError(f"{len(missing)} image(s) listed in train.txt are not in the images folder: {preview}")
    return files


def organize(cfg: OrganizeConfig, log: Log = print, progress=None, stop_event=None) -> dict:
    """Run the conversion. Returns a summary dict with the split sizes and paths."""
    files = validate(cfg)
    data_folder = cfg.data_location
    dataset_name = os.path.basename(os.path.normpath(data_folder))
    test_folder = os.path.join(cfg.test_location, dataset_name)
    labels_train = os.path.join(data_folder, "labels", "train")
    full_size = len(files)
    log(f"Dataset '{dataset_name}': {full_size} images listed in train.txt")

    check_stop(stop_event)
    test_files: list[str] = []
    if cfg.split_test:
        os.makedirs(os.path.join(test_folder, "labels", "val"), exist_ok=True)
        files, test_files = _split_off(files, cfg.test_size, cfg.group_individuals, cfg.seed,
                                       labels_train, os.path.join(test_folder, "labels", "val"), "test", log)

    val_files: list[str] = []
    if cfg.split_val:
        # Adjust the fraction so val_size refers to the FULL dataset (same as original).
        val_fraction = full_size * cfg.val_size / len(files)
        val_dir = os.path.join(data_folder, "labels", "val")
        os.makedirs(val_dir, exist_ok=True)
        files, val_files = _split_off(files, val_fraction, cfg.group_individuals, cfg.seed,
                                      labels_train, val_dir, "validation", log)
    train_files = files

    if cfg.remove_traintxt:
        os.remove(os.path.join(data_folder, "train.txt"))
        log("Removed train.txt")

    # Copy images into place.
    jobs = [(f, os.path.join(data_folder, "images", "train")) for f in train_files]
    jobs += [(f, os.path.join(data_folder, "images", "val")) for f in val_files]
    jobs += [(f, os.path.join(test_folder, "images", "val")) for f in test_files]
    log(f"\nCopying {len(jobs)} images...")
    for i, (f, dst_dir) in enumerate(jobs, 1):
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy(os.path.join(cfg.images_location, f), os.path.join(dst_dir, f))
        if progress and (i % 20 == 0 or i == len(jobs)):
            progress(i, len(jobs))

    # Rewrite data.yaml for training, and create one for the test set.
    yaml_path = os.path.join(data_folder, "data.yaml")
    with open(yaml_path, encoding="utf-8") as fh:
        names = (yaml.safe_load(fh) or {}).get("names", {})
    _write_yaml(yaml_path, names, data_folder, os.path.join("images", "train"), os.path.join("images", "val"))
    log(f"Wrote {yaml_path}")
    if test_files:
        test_yaml = os.path.join(test_folder, "data.yaml")
        # Ultralytics requires a 'train' entry; point both at the test images.
        _write_yaml(test_yaml, names, test_folder, os.path.join("images", "val"), os.path.join("images", "val"))
        log(f"Wrote {test_yaml} (use it to evaluate a model on the held-out test set)")

    summary = {"train": len(train_files), "val": len(val_files), "test": len(test_files),
               "dataset": os.path.abspath(data_folder),
               "test_folder": os.path.abspath(test_folder) if test_files else None}
    log(f"\nDone. train={summary['train']}  val={summary['val']}  test={summary['test']}")
    return summary
