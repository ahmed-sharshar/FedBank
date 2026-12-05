#!/usr/bin/env python3
"""OCTDL (Ufa Eye Research Institute): task OCTDL (AMD / DME / ERM / NO / RVO / VID; classes with < 20 patients are
not used).

Source: OCTDL.zip of Zenodo record 10839556. Classes and the patient-level split are fixed by the manifests.
Images: <data root>/IAMATA-25/OCTDL/<disease>/<file name>.jpg, EXIF-rotated RGB, shorter side <= 512 px, JPEG
quality 95.

    python scripts/datasets/octdl.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

INFO = Info(
    key="octdl", title="OCTDL", tasks=("OCTDL",), page="https://zenodo.org/records/10839556",
    licence="CC BY 4.0", citation="Kulyabin et al. 2024, OCTDL: optical coherence tomography dataset for image-based "
                                  "deep learning methods, Scientific Data 11:365")
ARCHIVE = Remote("OCTDL.zip", url="https://zenodo.org/records/10839556/files/OCTDL.zip?download=1",
                 md5="dec9766fc916202c45a333c4f5a09576", size=398564236)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    members = {stem(m): m for m in zip_names(archive) if m.endswith(".jpg")}   # file names are unique
    return {p: (("zip", str(archive), members[stem(p)]), "jpeg", None) for p in wanted if stem(p) in members}


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
