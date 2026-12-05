#!/usr/bin/env python3
"""MILK10k (ISIC 2025 challenge) training set, dermoscopic images: task MILK10k.

Source: the MILK10k training images on the public S3 bucket of the ISIC archive. The IAMATA-25 task uses the
dermoscopic image of each lesion (the close-up clinical images are not used); class labels and the lesion-level
split are fixed by the manifests. Images: <data root>/IAMATA-25/MILK10k/<ISIC id>.jpg, EXIF-rotated RGB, shorter
side <= 512 px, JPEG quality 95.

    python scripts/datasets/milk10k.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

INFO = Info(
    key="milk10k", title="MILK10k", tasks=("MILK10k",),
    page="https://challenge.isic-archive.com/data/ (MILK10k, doi:10.34970/648456)",
    licence="CC BY-NC 4.0 (ISIC challenge data)",
    citation="MILK study team, MILK10k, ISIC 2025 challenge, doi:10.34970/648456")
ARCHIVE = Remote("MILK10k_Training_Input.zip",
                 url="https://isic-archive.s3.amazonaws.com/challenges/milk10k/MILK10k_Training_Input.zip",
                 md5="0a1b5774dc3cf84e4b443484fe652af6", size=329178994)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    members = {stem(n): n for n in zip_names(archive) if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    return {p: (("zip", str(archive), members[stem(p)]), "jpeg", None) for p in wanted if stem(p) in members}


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
