#!/usr/bin/env python3
"""BUS-BRA (National Cancer Institute INCA, Rio de Janeiro): task BUS-BRA (benign / malignant).

Source: BUSBRA.zip of Zenodo record 8231412. The images are copied byte for byte (no conversion), as in the
MediCL18 preparation the authors started from. File name: <data root>/IAMATA-25/BUS-BRA/<sha256(source id)[:20]>.png
with source id 'BUS-BRA/BUSBRA.zip::BUSBRA/Images/<file>'. The patient-level split is fixed by the manifests.

    python scripts/datasets/bus_bra.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, medicl_name, run, zip_names  # noqa: E402

TASK = "BUS-BRA"
ARCHIVE_ID = "BUS-BRA/BUSBRA.zip"
INFO = Info(
    key="bus_bra", title="BUS-BRA", tasks=(TASK,), page="https://zenodo.org/records/8231412",
    licence="CC BY 4.0", citation="Gomez-Flores et al. 2024, BUS-BRA: a breast ultrasound dataset for assessing "
                                  "computer-aided diagnosis systems, Medical Physics 51:3110")
ARCHIVE = Remote("BUSBRA.zip", url="https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1",
                 md5="1f8b2be6476d58fc97bfb5e5a1ea9bab", size=133917740)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for m in zip_names(archive):
        if not m.endswith("/"):
            path = f"{TASK}/{medicl_name(f'{ARCHIVE_ID}::{m}', Path(m).suffix.lower())}"
            if path in wanted:
                jobs[path] = (("zip", str(archive), m), "copy", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
