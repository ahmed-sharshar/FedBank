#!/usr/bin/env python3
"""OLIVES (Retina Consultants of Texas), two clinical trials: OLIVES-Prime-IRF (PRIME, DR) and OLIVES-TREX-IRF
(TREX-DME, DME). Label = biomarker 'Fluid (IRF)' of each OCT B-scan (fixed by the IAMATA-25 manifests).

Source: Zenodo record 7105232. OLIVES.zip (33.9 GB) holds one ZIP per trial; this script extracts the two inner
ZIPs (Prime_FULL.zip, TREX_DME.zip) into the download cache and reads the B-scans from them. If you already have
the inner ZIPs, put them in <cache>/OLIVES/ and OLIVES.zip is not downloaded. Peak disk use is about 68 GB while
both the outer and the inner ZIPs exist; --remove-archives frees it at the end.
File names are anonymous: <data root>/IAMATA-25/<task>/<h>.jpg with h = sha1('20260904:<member of the inner
ZIP>')[:20]; EXIF-rotated RGB, shorter side <= 512 px, JPEG quality 95.

    python scripts/datasets/olives.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, extract_member, run, seeded_sha1, zip_names  # noqa: E402

TRIALS = {"Prime_FULL": "OLIVES-Prime-IRF", "TREX DME": "OLIVES-TREX-IRF"}
INFO = Info(
    key="olives", title="OLIVES", tasks=tuple(TRIALS.values()), page="https://zenodo.org/records/7105232",
    licence="CC BY 4.0", citation="Prabhushankar et al. 2022, OLIVES dataset, NeurIPS Datasets and Benchmarks")
OUTER = Remote("OLIVES.zip", url="https://zenodo.org/records/7105232/files/OLIVES.zip?download=1",
               md5="e08f4198aa919d6900bd30525c137933", size=33913178281)
INNER = (Remote("OLIVES/Prime_FULL.zip", md5="a9e95c5aadda4d020641859d61f63560", size=14408556388),
         Remote("OLIVES/TREX_DME.zip", md5="639cf99da16285c83b24ffeb50f8ceee", size=19549520242))


def fetch(ctx):
    if all((ctx.cache / r.name).is_file() for r in INNER):
        return [ctx.ensure(r) for r in INNER]
    outer = ctx.ensure(OUTER)
    return [extract_member(outer, r.name, ctx.cache / r.name, r, ctx.report) for r in INNER]


def plan(ctx, wanted, inner_zips):
    jobs = {}
    for archive in inner_zips:
        for n in zip_names(archive):
            if n.lower().endswith(".tif"):
                task = TRIALS.get(n.split("/")[0])
                path = f"{task}/{seeded_sha1(n)[:20]}.jpg"
                if path in wanted:
                    jobs[path] = (("zip", str(archive), n), "jpeg", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
