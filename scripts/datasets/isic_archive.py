#!/usr/bin/env python3
"""Two ISIC Archive collections, dermoscopic images: DERM12345 (collection 399; three dermatology centres in
Turkiye) and HIBA (collection 251; Hospital Italiano de Buenos Aires).

Source: the public ISIC Archive (no login). Only the images listed in the IAMATA-25 manifests are downloaded, one file
each, from the archive's public S3 bucket (https://isic-archive.s3.amazonaws.com/images/<ISIC id>.jpg; the same
files the ISIC API v2 lists under files.full for these collections). Classes (diagnosis_2 grouped into HAM10000-like
classes) and the patient-level split are fixed by the manifests. Images: <data root>/IAMATA-25/<task>/<ISIC id>.jpg,
EXIF-rotated RGB, shorter side <= 512 px, JPEG quality 95. Raw images are kept in <cache>/<task lower case>/images/.

    python scripts/datasets/isic_archive.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, fetch_many, manifest_paths, run, stem  # noqa: E402

COLLECTIONS = {"DERM12345": 399, "HIBA": 251}
INFO = Info(
    key="isic_archive", title="ISIC Archive collections (DERM12345, HIBA)", tasks=tuple(COLLECTIONS),
    page="https://api.isic-archive.com/collections/399/ (DERM12345), https://api.isic-archive.com/collections/251/ "
         "(HIBA)",
    licence="CC BY 4.0 (ISIC 'CC-BY' images)",
    citation="Yilmaz et al. 2024, DERM12345, Scientific Data; Ricci Lara et al. 2023, A dataset of skin lesion images "
             "collected in Argentina (HIBA), Scientific Data")
BUCKET = "https://isic-archive.s3.amazonaws.com/images"


def fetch(ctx):
    wanted = manifest_paths(ctx.manifests, INFO.tasks)
    items = [(f"{BUCKET}/{stem(p)}.jpg", ctx.cache / p.split("/")[0].lower() / "images" / f"{stem(p)}.jpg")
             for p in sorted(wanted)]
    fetch_many(items, workers=8)
    return None


def plan(ctx, wanted, _):
    jobs = {}
    for p in wanted:
        raw = ctx.cache / p.split("/")[0].lower() / "images" / f"{stem(p)}.jpg"
        if raw.is_file():
            jobs[p] = (("file", str(raw)), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
