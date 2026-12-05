#!/usr/bin/env python3
"""LIMUC (Labeled Images for Ulcerative Colitis, Marmara University School of Medicine): task LIMUC (Mayo 0-3).

Source: patient_based_classified_images.zip of Zenodo record 5827695 (one folder per patient, one sub-folder per
Mayo score). The patient-level split is fixed by the manifests. Images: <data root>/IAMATA-25/LIMUC/Mayo<k>/
<file stem>.jpg, RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/limuc.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

TASK = "LIMUC"
INFO = Info(
    key="limuc", title="LIMUC", tasks=(TASK,), page="https://zenodo.org/records/5827695",
    licence="CC BY 4.0", citation="Polat et al. 2022, Labeled Images for Ulcerative Colitis (LIMUC) dataset, Zenodo "
                                  "doi:10.5281/zenodo.5827695")
ARCHIVE = Remote("patient_based_classified_images.zip",
                 url="https://zenodo.org/records/5827695/files/patient_based_classified_images.zip?download=1",
                 md5="6d99c6b4f9b9bf3e210964d16439de42", size=1925339722)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for m in zip_names(archive):
        if m.lower().endswith(".bmp"):    # patient_based_classified_images/<patient>/Mayo <k>/<file>.bmp
            parts = m.split("/")
            path = f"{TASK}/{parts[2].replace(' ', '')}/{stem(m)}.jpg"
            if path in wanted:
                jobs[path] = (("zip", str(archive), m), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
