#!/usr/bin/env python3
"""ISIC 2019 training set, four Fed-ISIC2019 centres: ISIC-BCN, ISIC-Rosendahl, ISIC-MSK, ISIC-ViennaModern.

Source: the ISIC 2019 challenge training images (BCN20000 + HAM10000 + MSK), public S3 bucket of the ISIC archive.
The centre of every image follows FLamby's Fed-ISIC2019 assignment (centre 0 = BCN, 2 = ViennaModern, 3 =
Rosendahl, 4 = MSK) and the lesion-level split; both are fixed by the IAMATA-25 manifests, so only the image archive is
needed here. Images: <data root>/IAMATA-25/ISIC-<centre>/<ISIC id>.jpg, EXIF-rotated RGB, shorter side <= 512 px,
JPEG quality 95.

    python scripts/datasets/isic2019.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, run, stem, zip_names  # noqa: E402

INFO = Info(
    key="isic2019", title="ISIC 2019 (Fed-ISIC2019 centres)",
    tasks=("ISIC-BCN", "ISIC-Rosendahl", "ISIC-MSK", "ISIC-ViennaModern"),
    page="https://challenge.isic-archive.com/data/#2019 (centres: https://github.com/owkin/FLamby, fed_isic2019)",
    licence="CC BY-NC 4.0 (ISIC challenge data)",
    citation="Tschandl et al. 2018 (HAM10000); Codella et al. 2018; Combalia et al. 2019 (BCN20000); "
             "Ogier du Terrail et al. 2022 (FLamby)")
ARCHIVE = Remote("ISIC_2019_Training_Input.zip",
                 url="https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip",
                 size=9771618190)


def fetch(ctx):
    return ctx.ensure(ARCHIVE)


def plan(ctx, wanted, archive):
    members = {stem(n): n for n in zip_names(archive) if n.endswith(".jpg")}
    jobs = {}
    for path in wanted:
        member = members.get(stem(path))
        if member is not None:
            jobs[path] = (("zip", str(archive), member), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
