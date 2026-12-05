#!/usr/bin/env python3
"""TBX11K (chest X-rays, hospitals in China): task CXR-TBX11K (healthy / sick but non-TB / TB).

Source: TBX11K.zip from the Google Drive link of github.com/yun-liu/Tuberculosis. Official split: the images of
TBX11K/lists/TBX11K_train.txt are the train set and those of TBX11K_val.txt the test set (the official test labels
are hidden); the extra folders (DA, DB, Montgomery, Shenzhen) are not used. Images: <data root>/IAMATA-25/
CXR-TBX11K/<file stem>.jpg, RGB, shorter side <= 512 px, JPEG quality 95. If Google Drive refuses the automatic
download (quota), the script prints the link; save the file as <cache>/TBX11K.zip and re-run.

    python scripts/datasets/tbx11k.py --data-root ./data
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem  # noqa: E402

TASK = "CXR-TBX11K"
DRIVE_ID = "1r-oNYTPiPCOUzSjChjCIYTdkjBTugqxR"
INFO = Info(
    key="tbx11k", title="TBX11K", tasks=(TASK,), page="https://github.com/yun-liu/Tuberculosis",
    licence="CC BY-NC-SA 4.0", citation="Liu et al. 2020, Rethinking computer-aided tuberculosis diagnosis, CVPR")
ARCHIVE = Remote("TBX11K.zip", md5="908d7d8e3c2a98de5ba94e65f50f837b", size=3306757175,
                 url=f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t",
                 gdrive=DRIVE_ID, page=f"https://drive.google.com/file/d/{DRIVE_ID}/view (linked from "
                                       "https://github.com/yun-liu/Tuberculosis)")


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    with zipfile.ZipFile(archive) as z:
        for listed in ("TBX11K_train.txt", "TBX11K_val.txt"):
            for rel in z.read(f"TBX11K/lists/{listed}").decode().split():
                path = f"{TASK}/{stem(rel)}.jpg"
                if path in wanted:
                    jobs[path] = (("zip", str(archive), f"TBX11K/imgs/{rel}"), "jpeg8", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
