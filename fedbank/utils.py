"""Reproducibility, logging and small I/O helpers."""
from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed every generator and make GPU computations deterministic (as in every run of the paper)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # must precede the first cuBLAS call
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.enable_flash_sdp(False)                 # deterministic attention kernel
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S",
                        handlers=handlers, force=True)


def save_json(value, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


class CosineSchedule(torch.optim.lr_scheduler.LRScheduler):
    """Per-epoch cosine decay lr_e = lr_0 cos(99 pi e / (200 (E - 1))) (the schedule of Mammoth's ViT methods)."""

    def __init__(self, optimizer, epochs: int):
        self.epochs = epochs
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch == 0:
            return list(self.base_lrs)
        factor = math.cos((99 * math.pi * self.last_epoch) / (200 * (self.epochs - 1)))
        return [base * factor for base in self.base_lrs]
