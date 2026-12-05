#!/usr/bin/env python3
"""Paediatric chest X-rays of Kermany et al. 2018 (Guangzhou Women and Children's Medical Center): task CXR-Kermany3
(normal / bacterial pneumonia / viral pneumonia, from the file names).

Source: ChestXRay2017.zip of Mendeley Data rscbjbr9sj v2. The official train and test folders are pooled and re-split
by the patient key of the file name; that split is fixed by the manifests. The images are copied byte for byte.
File name: <data root>/IAMATA-25/CXR-Kermany3/<official split>_<file name> (e.g. train_person1_bacteria_1.jpeg).

    python scripts/datasets/kermany_cxr.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, zip_names  # noqa: E402

TASK = "CXR-Kermany3"
SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
INFO = Info(
    key="kermany_cxr", title="Kermany paediatric chest X-ray", tasks=(TASK,),
    page="https://data.mendeley.com/datasets/rscbjbr9sj/2", licence="CC BY 4.0",
    citation="Kermany et al. 2018, Identifying medical diagnoses and treatable diseases by image-based deep "
             "learning, Cell 172:1122")
ARCHIVE = Remote("ChestXRay2017.zip", md5="31f7795c7339c5c91e172ef912209c76", size=1235512464,
                 sha256="13efc055629733dbab07877f8b3c9f81097840dbcdaa326a8542322c2281ce36",
                 url="https://data.mendeley.com/public-files/datasets/rscbjbr9sj/files/"
                     "f12eaf6d-6023-432f-acc9-80c9d7393433/file_downloaded")


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for m in zip_names(archive):
        if m.endswith("/") or "__MACOSX" in m or not m.startswith("chest_xray/") or Path(m).suffix.lower() not in SUFFIXES:
            continue
        parts = m.split("/")              # chest_xray/<train|test>/<NORMAL|PNEUMONIA>/<file>
        path = f"{TASK}/{parts[1]}_{parts[3]}"
        if path in wanted and path not in jobs:            # first occurrence, as in the authors' extraction
            jobs[path] = (("zip", str(archive), m), "copy", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
