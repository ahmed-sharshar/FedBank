"""The hospital stream, label budgets and data loaders.

A stream is described by ``manifests/<stream>/stream.json`` and one pair of gzip CSV files per hospital, listed in
joining order:

* ``task_XX_train.csv.gz`` -- columns ``path,label,rank``: every training image of the hospital at budget @100, its
  label within the hospital's own label set, and its rank within its class in a fixed (hash-based) order;
* ``task_XX_test.csv.gz``  -- columns ``path,label``: the hospital's held-out test images.

An image is read from ``<data root>/<image_root>/<path>``. Budget @B keeps, per class, the images of rank below
k = max(1, ceil(n_c * B / 100)) for a class of n_c images, so budgets are nested (@2 within @5 within @10 ...).

Every hospital keeps its ``canonical_id``: loader seeds and panel hashes depend on it (never on the position in the
stream), so a hospital sees the same images, panels and augmentations in any joining order.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode

# The backbone (ViT AugReg) expects inputs normalised with mean = std = 0.5.
MEAN, STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
TEST_TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


@dataclass
class Hospital:
    """One hospital (site) of the stream with its own classification task."""
    index: int                      # position in the joining order
    name: str
    family: str                     # imaging family (used only by the family-scope ablation)
    num_classes: int
    canonical_id: int               # stream-independent identity (seeds, panel hash)
    canonical_class_start: int      # its first label in the canonical definition (panel hash)
    panel_key_prefix: str           # image identifiers of the panel hash: <prefix>/<path without the hospital dir>
    train: list                     # [(path, label)] at the requested budget, in loader order
    test: list                      # [(path, label)]


class ImageList(Dataset):
    """(image, label) pairs read from disk, after the EXIF orientation."""

    def __init__(self, root: Path, records, transform):
        self.root, self.records, self.transform = Path(root), list(records), transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        with Image.open(self.root / path) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        return self.transform(image), int(label)


def _read_csv(path: Path):
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


class Stream:
    """The hospitals of one stream at one label budget, in joining order (``order``: a list of hospital names)."""

    def __init__(self, manifest_dir: str | Path, data_root: str | Path, budget: int, order=None):
        manifest_dir = Path(manifest_dir)
        meta = json.loads((manifest_dir / "stream.json").read_text())
        if not 1 <= budget <= 100:
            raise ValueError("the budget is a percentage in 1..100")
        self.name, self.budget = meta["name"], budget
        self.image_root = Path(data_root) / meta["image_root"]
        entries = {e["name"]: e for e in meta["tasks"]}
        names = list(order) if order else [e["name"] for e in meta["tasks"]]
        if sorted(names) != sorted(entries):
            raise ValueError("task_order must list every hospital of the manifest exactly once")
        self.hospitals = []
        for i, name in enumerate(names):
            entry = entries[name]
            rows = _read_csv(manifest_dir / entry["train"])
            counts = defaultdict(int)
            for r in rows:
                counts[int(r["label"])] += 1
            keep = {c: max(1, math.ceil(n * budget / 100)) for c, n in counts.items()}
            train = [(r["path"], int(r["label"])) for r in rows if int(r["rank"]) < keep[int(r["label"])]]
            test = [(r["path"], int(r["label"])) for r in _read_csv(manifest_dir / entry["test"])]
            self.hospitals.append(Hospital(index=i, name=name, family=entry["family"], num_classes=entry["num_classes"],
                                           canonical_id=entry["canonical_id"],
                                           canonical_class_start=entry["canonical_class_start"],
                                           panel_key_prefix=entry.get("panel_key_prefix", name),
                                           train=train, test=test))

    def __len__(self):
        return len(self.hospitals)

    def dataset(self, records, train: bool):
        return ImageList(self.image_root, records, TRAIN_TRANSFORM if train else TEST_TRANSFORM)


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)


def train_loader(stream, hospital: Hospital, cfg):
    """Shuffled training loader. Small hospitals get a smaller batch so that every epoch has at least
    ``min_steps_per_epoch`` optimiser steps: batch = clamp(ceil(n / steps), min_batch_size, batch_size)."""
    n = len(hospital.train)
    batch = max(cfg.min_batch_size, min(cfg.batch_size, math.ceil(n / cfg.min_steps_per_epoch)))
    return DataLoader(stream.dataset(hospital.train, train=True), batch_size=batch, shuffle=True,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
                      worker_init_fn=_seed_worker, persistent_workers=False,
                      generator=torch.Generator().manual_seed(cfg.seed + 10_000 * hospital.canonical_id + 1))


def feature_loader(stream, hospital: Hospital, records, cfg, batch_size: int):
    """Deterministic loader of training images with the evaluation transform (panels, head)."""
    return DataLoader(stream.dataset(records, train=False), batch_size=batch_size, shuffle=False,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
                      persistent_workers=False,
                      generator=torch.Generator().manual_seed(cfg.seed + hospital.canonical_id * 10_000))


def test_loader(stream, hospital: Hospital, cfg):
    """The hospital's held-out test images."""
    return DataLoader(stream.dataset(hospital.test, train=False), batch_size=cfg.batch_size, shuffle=False,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
                      generator=torch.Generator().manual_seed(cfg.seed))
