#!/usr/bin/env python3
"""RSNA Pneumonia Detection Challenge, stage-2 training DICOMs (NIH Clinical Center images, RSNA/STR labels):
task CXR-RSNA (Lung Opacity / No Lung Opacity - Not Normal / Normal).

Source: the Kaggle dataset mirror parin30/rsna-pneumonia-detection (a ZIP of the challenge's stage-2 DICOMs), as
in the MediCL18 preparation the authors started from. Kaggle needs an account: with the Kaggle CLI installed and your
own API token set up, the download is automatic; otherwise download the ZIP from the dataset page in the browser and
save it as <cache>/rsna-pneumonia-detection.zip. The challenge terms of use apply
(https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules).

Conversion (as MediCL18): DICOM pixel data min-max scaled to 8 bit (MONOCHROME1 inverted), PNG (zlib level 1).
File name: <data root>/IAMATA-25/CXR-RSNA/<sha256(source id)[:20]>.png with source id
'RSNA-Pneumonia/rsna-pneumonia-detection.zip::drive-download-20240112T131344Z-002/stage_2_train_images/<patient>.dcm'.
The id is built from the DICOM's folder and file name only, so a ZIP with another top folder (e.g. the challenge's
own stage_2_train_images) gives the same names. The 3,000 / 600 per-class subset is fixed by the manifests.

    python scripts/datasets/rsna_pneumonia.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, medicl_name, run, zip_names  # noqa: E402

TASK = "CXR-RSNA"
ARCHIVE_ID = "RSNA-Pneumonia/rsna-pneumonia-detection.zip"
PREFIX = "drive-download-20240112T131344Z-002"
INFO = Info(
    key="rsna_pneumonia", title="RSNA Pneumonia (stage 2)", tasks=(TASK,),
    page="https://www.kaggle.com/datasets/parin30/rsna-pneumonia-detection (mirror of "
         "https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/data)",
    licence="RSNA Pneumonia Detection Challenge terms of use (research)",
    citation="Shih et al. 2019, Augmenting the NIH chest radiograph dataset with expert annotations of possible "
             "pneumonia, Radiology: AI 1(1):e180041; Wang et al. 2017 (ChestX-ray8)")
ARCHIVE = Remote("rsna-pneumonia-detection.zip", kaggle="parin30/rsna-pneumonia-detection",
                 sha256="403c3805c8b6a9e130d46f7655d7dff3e0287eeae31a2974db6bf59c5d89a330", size=3934425066,
                 strict=False, page="https://www.kaggle.com/datasets/parin30/rsna-pneumonia-detection")


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for m in zip_names(archive):
        parts = m.split("/")
        if m.lower().endswith(".dcm") and len(parts) >= 2 and parts[-2] == "stage_2_train_images":
            path = f"{TASK}/{medicl_name(f'{ARCHIVE_ID}::{PREFIX}/{parts[-2]}/{parts[-1]}', '.png')}"
            if path in wanted:
                jobs[path] = (("zip", str(archive), m), "dicom", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
