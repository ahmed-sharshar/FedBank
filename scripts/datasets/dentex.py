#!/usr/bin/env python3
"""DENTEX (MICCAI 2023 challenge, panoramic X-rays from Turkish dental institutions): task Dental-DENTEX.

Source: training_data.zip of Zenodo record 7812323 (10.9 GB); only its quadrant-enumeration-disease subset (705
radiographs with diagnosis boxes) is used. Every diagnosis box becomes one tooth-level crop: the COCO box enlarged
by 25% of its width / height on every side, clipped to the image; label = diagnosis (0 impacted, 1 caries, 2
periapical lesion, 3 deep caries; fixed by the manifests). Images: <data root>/IAMATA-25/Dental-DENTEX/<radiograph
stem>_<annotation id>.jpg; cropped, RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/dentex.py --data-root ./data
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem  # noqa: E402

TASK = "Dental-DENTEX"
INFO = Info(
    key="dentex", title="DENTEX", tasks=(TASK,), page="https://zenodo.org/records/7812323",
    licence="CC BY 4.0", citation="Hamamci et al. 2023, DENTEX: an abnormal tooth detection with dental enumeration "
                                  "and diagnosis benchmark for panoramic X-rays, arXiv:2305.19112")
ARCHIVE = Remote("training_data.zip", url="https://zenodo.org/records/7812323/files/training_data.zip?download=1",
                 md5="eba0c44fa4c6e8ec221db3009eccc1f9", size=10927391529)
BASE = "training_data/quadrant-enumeration-disease/"
MARGIN = 0.25


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    with zipfile.ZipFile(archive) as z:
        annotations = json.loads(z.read(BASE + "train_quadrant_enumeration_disease.json"))
    images = {i["id"]: i for i in annotations["images"]}
    jobs = {}
    for a in annotations["annotations"]:
        im = images[a["image_id"]]
        x, y, bw, bh = a["bbox"]
        box = (max(0, round(x - MARGIN * bw)), max(0, round(y - MARGIN * bh)),
               min(im["width"], round(x + bw + MARGIN * bw)), min(im["height"], round(y + bh + MARGIN * bh)))
        if box[2] - box[0] < 16 or box[3] - box[1] < 16:
            continue
        path = f"{TASK}/{stem(im['file_name'])}_{a['id']}.jpg"
        if path in wanted:
            jobs[path] = (("zip", str(archive), BASE + "xrays/" + im["file_name"]), "jpeg8", box)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
