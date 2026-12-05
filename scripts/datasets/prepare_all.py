#!/usr/bin/env python3
"""Download and prepare all 25 IAMATA-25 sites (19 sources) into <data root>/IAMATA-25, then check every manifest image.

Runs the per-source scripts of this directory in turn with the same options; a source that needs a manual step
(Kaggle login for RSNA, Hugging Face terms for SPIDER-breast, a Google Drive quota) is reported and skipped, and the
others continue. Re-running skips finished sources. See DATASETS.md for sizes and the manual steps.

    python scripts/datasets/prepare_all.py --data-root ./data --workers 8
    python scripts/datasets/prepare_all.py --data-root ./data --only octdl limuc     # a subset
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Report, base_parser  # noqa: E402

# One module per source; the order follows the first appearance of a source in the IAMATA-25 task order.
SOURCES = ("isic2019", "octdl", "rsna_pneumonia", "gastrovision", "dentex", "spider_breast", "bus_bra", "olives",
           "tbx11k", "isic_archive", "limuc", "mopg7", "milk10k", "bus_uclm", "neh_ut", "kermany_cxr", "panoradent",
           "busi", "pad_ufes20")


def main() -> int:
    parser = base_parser(__doc__)
    parser.add_argument("--only", nargs="+", choices=SOURCES, metavar="SOURCE", help=f"sources to run: {SOURCES}")
    parser.add_argument("--skip", nargs="+", choices=SOURCES, default=(), metavar="SOURCE", help="sources to skip")
    args = parser.parse_args()
    shared = ["--data-root", str(args.data_root), "--manifests", str(args.manifests), "--workers", str(args.workers)]
    if args.downloads is not None:
        shared += ["--downloads", str(args.downloads)]
    if args.remove_archives:
        shared.append("--remove-archives")
    report = Report("IAMATA-25 datasets")
    for name in args.only or SOURCES:
        if name not in args.skip:
            importlib.import_module(name).main(shared, report)
    import verify_data
    missing = verify_data.check(args.data_root, args.manifests, checksums=False)
    if missing:
        report.failed.append(("manifest check", f"{missing} listed images are missing"))
    return report.summary()


if __name__ == "__main__":
    raise SystemExit(main())
