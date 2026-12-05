#!/usr/bin/env python3
"""BUSI (Baheya Hospital, Cairo), curated duplicate-free release: task BUS-BUSI (normal / benign / malignant).

Source: 'Curated BUSI.zip' of Zenodo record 19047974 (stored here as Curated_BUSI.zip). Labels come from the file
names; the split into near-duplicate components is fixed by the manifests. Images: <data root>/IAMATA-25/BUS-BUSI/
<file stem>.jpg, RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/busi.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

TASK = "BUS-BUSI"
INFO = Info(
    key="busi", title="BUSI (curated)", tasks=(TASK,), page="https://zenodo.org/records/19047974",
    licence="CC BY 4.0", citation="Al-Dhabyani et al. 2020, Dataset of breast ultrasound images, Data in Brief "
                                  "28:104863 (curated release: Zenodo 19047974)")
ARCHIVE = Remote("Curated_BUSI.zip", url="https://zenodo.org/records/19047974/files/Curated%20BUSI.zip?download=1",
                 md5="88adb701f5cb7a3313033816e50049d2", size=57126277)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for n in zip_names(archive):
        if n.lower().endswith(".png") and "/images/" in n and "__MACOSX" not in n:
            path = f"{TASK}/{stem(n)}.jpg"
            if path in wanted:
                jobs[path] = (("zip", str(archive), n), "jpeg8", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
