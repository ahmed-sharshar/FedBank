#!/usr/bin/env python3
"""NEH-UT 2021 retinal OCT (Noor Eye Hospital, Tehran): task NEH-UT-OCT (NORMAL / DRUSEN / CNV per B-scan).

Source: NEH_UT_2021RetinalOCTDataset.zip of Mendeley Data 8kt969dhx6 v2 (stored here as NEH-UT.zip). The label of a
B-scan is the suffix of its file name (<index>_<label>), not the volume's class folder; the split by case is fixed
by the manifests. Images: <data root>/IAMATA-25/NEH-UT-OCT/<volume class>/<case>/<eye>/<file stem>.jpg (eye = the
OD / OS sub-folder where the case has one, else 'eye1'); EXIF-rotated RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/neh_ut.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

TASK = "NEH-UT-OCT"
INFO = Info(
    key="neh_ut", title="NEH-UT 2021 retinal OCT", tasks=(TASK,), page="https://data.mendeley.com/datasets/8kt969dhx6/2",
    licence="CC BY 4.0", citation="Sotoudeh-Paima et al. 2022, Multi-scale convolutional neural network for automated "
                                  "AMD classification using retinal OCT images, Comput. Biol. Med. 144:105368")
ARCHIVE = Remote("NEH-UT.zip", md5="b1cdb7913b0d7a15bb04beb165f147ff", size=4211618104,
                 sha256="048467aed6f92ec0ea70c70392b074790b3043b7786ce6398cd9b215bc038f29",
                 url="https://data.mendeley.com/public-files/datasets/8kt969dhx6/files/"
                     "d71da0c2-e314-4014-bec3-dcf6365b5ee1/file_downloaded")


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for m in sorted(zip_names(archive)):
        parts = m.split("/")              # NEH_UT_2021RetinalOCTDataset/<class>/<case>[/<eye>]/<index>_<label>.<ext>
        if m.endswith("/") or len(parts) not in (4, 5):
            continue
        volume_class, case = parts[1], parts[2]
        eye = parts[3] if len(parts) == 5 else "eye1"
        path = f"{TASK}/{volume_class}/{case}/{eye}/{stem(parts[-1])}.jpg"
        if path in wanted:
            jobs[path] = (("zip", str(archive), m), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
