#!/usr/bin/env python3
"""Check that every image listed in manifests/iamata25 exists under <data root>/IAMATA-25 (and, with --checksums, that
its md5 equals the authors' copy in manifests/iamata25/checksums.csv.gz).

A checksum mismatch is reported as a warning, not an error: re-encoding with another Pillow / libjpeg / zlib build
can change the bytes of a prepared JPEG or PNG without changing what it shows. The exit status is 1 only if images
are missing (or, with --strict, if any checksum differs).

    python scripts/datasets/verify_data.py --data-root ./data
    python scripts/datasets/verify_data.py --data-root ./data --checksums
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import MANIFESTS, file_digest, read_checksums, read_csv_gz  # noqa: E402


def check(data_root: Path, manifests: Path = MANIFESTS, checksums: bool = False, show: int = 5) -> int:
    """Print per-task counts; returns the number of missing images (mismatches are only printed)."""
    meta = json.loads((manifests / "stream.json").read_text())
    base = data_root / meta["image_root"]
    sums = read_checksums(manifests) if checksums else {}
    if checksums and not sums:
        print(f"no checksums.csv.gz in {manifests}; checksum comparison skipped")
    print(f"\n{meta['name']}: images under {base}")
    total_missing = total_differ = 0
    examples = []
    for number, task in enumerate(meta["tasks"], start=1):
        cells = []
        for side in ("train", "test"):
            paths = [row["path"] for row in read_csv_gz(manifests / task[side])]
            present = [p for p in paths if (base / p).is_file()]
            missing = len(paths) - len(present)
            total_missing += missing
            examples += [p for p in paths if not (base / p).is_file()][:max(0, show - len(examples))]
            cell = f"{side} {len(present)}/{len(paths)}"
            if sums:
                with ThreadPoolExecutor(8) as pool:
                    digests = list(pool.map(lambda p: file_digest(base / p), present))
                differ = sum(sums.get(p) != d for p, d in zip(present, digests))
                total_differ += differ
                cell += f" md5-identical {len(present) - differ}"
            cells.append(cell + ("" if not missing else f" MISSING {missing}"))
        print(f"  T{number:02d} {task['name']:<30.30} " + " | ".join(cells))
    for path in examples:
        print(f"    missing: {base / path}")
    print(f"  -> {'all listed images present' if not total_missing else f'{total_missing} missing'}"
          + (f"; {total_differ} differ from the authors' md5 (warning)" if sums else ""))
    check.differ = total_differ
    return total_missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="dataset root (default: ./data)")
    parser.add_argument("--manifests", type=Path, default=MANIFESTS, help="IAMATA-25 manifests (default: <repo>/manifests/iamata25)")
    parser.add_argument("--checksums", action="store_true", help="also compare md5 with manifests/iamata25/checksums.csv.gz")
    parser.add_argument("--strict", action="store_true", help="with --checksums: a differing md5 is an error")
    args = parser.parse_args()
    missing = check(args.data_root, args.manifests, args.checksums)
    return 1 if missing or (args.strict and getattr(check, "differ", 0)) else 0


if __name__ == "__main__":
    raise SystemExit(main())
