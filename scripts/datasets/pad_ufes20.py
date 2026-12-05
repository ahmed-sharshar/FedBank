#!/usr/bin/env python3
"""PAD-UFES-20 (Federal University of Espirito Santo, smartphone images of skin lesions): task PAD-UFES20.

Source: the 'download all' ZIP of Mendeley Data zr7vgbcyr2 v1 (stored here as zr7vgbcyr2-1.zip), which holds the
images in three inner ZIPs (images/imgs_part_{1,2,3}.zip); these are extracted into the cache. The images are copied
byte for byte, as in the MediCL18 preparation the authors started from. File name: <data root>/IAMATA-25/PAD-UFES20/
<sha256(source id)[:20]>.png with source id 'PAD-UFES20/zr7vgbcyr2-1.zip::images/imgs_part_<k>.zip::<member>'.
Mendeley builds the outer ZIP on request, so its checksum may change; the per-image checksums decide. The
patient-level split is fixed by the manifests.

    python scripts/datasets/pad_ufes20.py --data-root ./data
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, Remote, extract_member, medicl_name, run, zip_names  # noqa: E402

TASK = "PAD-UFES20"
ARCHIVE_ID = "PAD-UFES20/zr7vgbcyr2-1.zip"
INNER = tuple(f"images/imgs_part_{k}.zip" for k in (1, 2, 3))
INFO = Info(
    key="pad_ufes20", title="PAD-UFES-20", tasks=(TASK,), page="https://data.mendeley.com/datasets/zr7vgbcyr2/1",
    licence="CC BY 4.0", citation="Pacheco et al. 2020, PAD-UFES-20: a skin lesion dataset composed of patient data "
                                  "and clinical images collected from smartphones, Data in Brief 32:106221")
ARCHIVE = Remote("zr7vgbcyr2-1.zip", url="https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1",
                 md5="1ac1f5078624fa08280307901e4e916f", size=3593344681, strict=False)


def fetch(ctx):
    if all((ctx.cache / inner).is_file() for inner in INNER):
        return {inner: ctx.cache / inner for inner in INNER}
    outer = ctx.ensure(ARCHIVE)
    return {inner: extract_member(outer, inner, ctx.cache / inner) for inner in INNER}


def plan(ctx, wanted, inner_zips):
    jobs = {}
    for inner, path_on_disk in inner_zips.items():
        for m in zip_names(path_on_disk):
            if not m.endswith("/"):
                path = f"{TASK}/{medicl_name(f'{ARCHIVE_ID}::{inner}::{m}', Path(m).suffix.lower())}"
                if path in wanted:
                    jobs[path] = (("zip", str(path_on_disk), m), "copy", None)
    return jobs


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
