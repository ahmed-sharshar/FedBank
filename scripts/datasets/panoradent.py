#!/usr/bin/env python3
"""PanoraDent v1 (Sylhet, Bangladesh), one hospital: Dental-PanoraDent-MountAdora (Mount Adora Hospital).

Source: PanoraDent_DiB_v1.zip of Mendeley Data 2w8ppb94s4 v1 (stored here as panoradent.zip). The hospital of each
radiograph comes from PanoraDent/metadata/image_metadata.csv. Every YOLO box of a kept finding (caries, root-canal
treated, impacted third molar, missing tooth, retained root, periapical lesion, tooth fracture, periodontal pocket,
attrition) becomes one tooth-level crop: the box enlarged by 25% of its width / height on every side, clipped to the
image. File name <data root>/IAMATA-25/Dental-PanoraDent-MountAdora/<h>_<k>.jpg with h =
sha1('20260904:PanoraDent/images/<Image_ID>')[:12] and k = the line of the box in the YOLO label file; cropped,
RGB, shorter side <= 512 px, JPEG quality 95. Classes and the split by radiograph are fixed by the manifests.

    python scripts/datasets/panoradent.py --data-root ./data
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, seeded_sha1, stem, yolo_crops  # noqa: E402

TASK, HOSPITAL = "Dental-PanoraDent-MountAdora", "Mount Adora Hospital"
INFO = Info(
    key="panoradent", title="PanoraDent", tasks=(TASK,), page="https://data.mendeley.com/datasets/2w8ppb94s4/1",
    licence="CC BY 4.0", citation="PanoraDent, Mendeley Data doi:10.17632/2w8ppb94s4.1 (Data in Brief)")
ARCHIVE = Remote("panoradent.zip", md5="c1cf73936eed6c776458cf6a5f52826e", size=596658792,
                 sha256="2ffed8b586732505a369ab244092e16564ccbe01bde9cf2c0959301103d45236",
                 url="https://data.mendeley.com/public-files/datasets/2w8ppb94s4/files/"
                     "5101eae6-e1e7-4871-9547-72743c36e70a/file_downloaded")
NAMES = ["Attrition", "Cyst", "Dental Caries", "Endodontically Treated Tooth", "Impacted Third Molar", "Missing Tooth",
         "Periapical Abnormality", "Periapical Lesion", "Periodontal Pocket", "Retained Root", "Tooth Fracture"]
KEEP = {"Dental Caries": "caries", "Endodontically Treated Tooth": "root_canal_treated",
        "Impacted Third Molar": "impacted_third_molar", "Missing Tooth": "missing_tooth",
        "Retained Root": "retained_root", "Periapical Lesion": "periapical_lesion", "Tooth Fracture": "tooth_fracture",
        "Periodontal Pocket": "periodontal_pocket", "Attrition": "attrition"}


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    keys = {Path(p).stem[:12] for p in wanted}
    jobs = {}
    with zipfile.ZipFile(archive) as z:
        meta = csv.DictReader(io.StringIO(z.read("PanoraDent/metadata/image_metadata.csv").decode("utf-8-sig")))
        members = set(z.namelist())
        for r in meta:
            image = f"PanoraDent/images/{r['Image_ID']}"
            label = f"PanoraDent/labels/{stem(r['Image_ID'])}.txt"
            key = seeded_sha1(image)[:12]
            if r["hospital"] != HOSPITAL or label not in members or key not in keys:
                continue
            for k, box in yolo_crops(z, image, label, NAMES, KEEP, 0.25):
                path = f"{TASK}/{key}_{k:02d}.jpg"
                if path in wanted:
                    jobs[path] = (("zip", str(archive), image), "jpeg8", box)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
