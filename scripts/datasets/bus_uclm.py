#!/usr/bin/env python3
"""BUS-UCLM (Hospital General Universitario de Ciudad Real, Spain): task BUS-UCLM (normal / benign / malignant).

Source: the 'download all' ZIP of Mendeley Data 7fvgj4jsp7 v3 (stored here as bus_uclm.zip). The images listed in
BUS-UCLM/INFO.csv are used (masks are not); labels and the patient-level split are fixed by the manifests. Images:
<data root>/IAMATA-25/BUS-UCLM/<file stem>.jpg, RGB, shorter side <= 512 px, JPEG quality 95. Mendeley builds the
ZIP on request, so its checksum may change; the per-image checksums decide.

    python scripts/datasets/bus_uclm.py --data-root ./data
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem  # noqa: E402

TASK = "BUS-UCLM"
INFO = Info(
    key="bus_uclm", title="BUS-UCLM", tasks=(TASK,), page="https://data.mendeley.com/datasets/7fvgj4jsp7/3",
    licence="CC BY 4.0", citation="Vallez et al. 2025, BUS-UCLM breast ultrasound lesion segmentation dataset, "
                                  "Mendeley Data doi:10.17632/7fvgj4jsp7.3")
ARCHIVE = Remote("bus_uclm.zip", url="https://data.mendeley.com/public-api/zip/7fvgj4jsp7/download/3",
                 md5="66fea5503ae433b324be1cbf54ca8866", size=336713241, strict=False)
BASE = "BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM/"


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    with zipfile.ZipFile(archive) as z:
        info = list(csv.DictReader(io.StringIO(z.read(BASE + "INFO.csv").decode("utf-8-sig")), delimiter=";"))
    jobs = {}
    for r in info:
        path = f"{TASK}/{stem(r['Image'])}.jpg"
        if path in wanted:
            jobs[path] = (("zip", str(archive), BASE + "images/" + r["Image"]), "jpeg8", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
