#!/usr/bin/env python3
"""GastroVision (Baerum Hospital, Norway + Karolinska University Hospital, Sweden): task GastroVision.

Source: Gastrovision.zip of the OSF project 84e7f. The 20 classes with >= 40 images and the split into near-duplicate
components are fixed by the IAMATA-25 manifests. File names are anonymous: <data root>/IAMATA-25/GastroVision/<h>.jpg with
h = sha1('20260904:<zip member>')[:16]; EXIF-rotated RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/gastrovision.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, seeded_sha1, zip_names  # noqa: E402

TASK = "GastroVision"
INFO = Info(
    key="gastrovision", title="GastroVision", tasks=(TASK,), page="https://osf.io/84e7f/",
    licence="CC BY 4.0", citation="Jha et al. 2023, GastroVision, arXiv:2307.08140")
ARCHIVE = Remote("Gastrovision.zip", url="https://osf.io/download/gvx3q/",
                 md5="90aabf906e153f7bac4548765402d4c7", size=1793518442)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    jobs = {}
    for n in zip_names(archive):
        if n.lower().endswith((".jpg", ".png")) and n.count("/") >= 2:   # Gastrovision/<class>/<file>
            path = f"{TASK}/{seeded_sha1(n)[:16]}.jpg"
            if path in wanted:
                jobs[path] = (("zip", str(archive), n), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
