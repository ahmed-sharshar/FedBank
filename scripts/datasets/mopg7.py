#!/usr/bin/env python3
"""MOPG-7 (Bangladesh), two dental centres: Dental-MOPG-Sonia (Sonia Nursing Home, file prefix '0') and
Dental-MOPG-IbnSina (Ibn Sina D. Lab & Consultation Center, prefix 'ibn').

Every YOLO box of a kept class (missing tooth, crown, root-canal treated, caries, broken-down tooth, wisdom tooth;
the whole-image 'Healthy OPG' boxes are not used) becomes one tooth-level crop: the box enlarged by 25% of its
width / height on every side, clipped to the image. File name <data root>/IAMATA-25/<task>/<h>_<k>.jpg with
h = sha1('20260904:<image member>')[:12] and k = the line of the box in the YOLO label file; cropped, RGB, shorter
side <= 512 px, JPEG quality 95.

Source. The authors used MOPG-7 version 2 (Mendeley Data t66ytdrhf2, doi:10.17632/t66ytdrhf2.2, file mopg7.zip,
1,706,123,442 bytes, md5 d17d2ae9506b0ec163a5a41b0a416651). That record was removed from Mendeley Data at the
dataset authors' request (both versions; checked 2026-12-05) and replaced by a revised release (Mendeley Data
24wytrvtcz v1, MOPG-7.zip, 2026-11-26) in which some radiographs are re-encoded or dropped and many label files
changed. Therefore:

* If you have the version-2 archive, put it at <cache>/mopg7.zip: the crops are recomputed from its YOLO labels
  and reproduce the paper's images exactly.
* Otherwise the revised release is downloaded and the crops are cut at the authors' recorded boxes
  (source_maps/mopg7_crops.csv.gz: crop file, version-2 image member, pixel box) from the radiograph with the same
  file name. Crops of radiographs that are byte-identical in both releases are identical (most of Sonia); the
  Ibn Sina radiographs were re-encoded in the revised release, so their crops differ slightly in pixel values;
  crops of radiographs missing from the revised release cannot be produced and are reported as missing.

    python scripts/datasets/mopg7.py --data-root ./data
"""
from __future__ import annotations

import csv
import gzip
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import SOURCE_MAPS, Info, Remote, run, seeded_sha1, stem, yolo_crops, zip_names  # noqa: E402

SITES = (("0", "Dental-MOPG-Sonia"), ("ibn", "Dental-MOPG-IbnSina"))
INFO = Info(
    key="mopg7", title="MOPG-7", tasks=tuple(t for _, t in SITES),
    page="https://doi.org/10.17632/t66ytdrhf2.2 (withdrawn; revised release https://data.mendeley.com/datasets/24wytrvtcz/1)",
    licence="CC BY 4.0", citation="MOPG-7: a multi-clinic dental panoramic radiograph dataset with expert YOLO labels, "
                                  "Mendeley Data, doi:10.17632/t66ytdrhf2.2")
V2 = Remote("mopg7.zip", md5="d17d2ae9506b0ec163a5a41b0a416651", size=1706123442,
            page="https://doi.org/10.17632/t66ytdrhf2.2 (withdrawn from Mendeley Data; use your own copy)")
REVISED = Remote("MOPG-7.zip", size=1595370013,
                 sha256="014a803cc256ae00efd0314c4eb6691d9d4fa58f42d85cf42d140420e7d36daa",
                 url="https://data.mendeley.com/public-files/datasets/24wytrvtcz/files/"
                     "76f4d130-4d38-4e46-b250-40d7cadff7e6/file_downloaded",
                 page="https://data.mendeley.com/datasets/24wytrvtcz/1")
CROP_TABLE = SOURCE_MAPS / "mopg7_crops.csv.gz"
NAMES = ["Missing Teeth", "Dental Crown", "Root Canal", "Caries", "Broken Down Teeth", "Wisdom Teeth", "Healthy OPG"]
KEEP = {"Missing Teeth": "missing_tooth", "Dental Crown": "crown", "Root Canal": "root_canal_treated",
        "Caries": "caries", "Broken Down Teeth": "broken_down_tooth", "Wisdom Teeth": "wisdom_tooth"}


def fetch(ctx):
    if (ctx.cache / V2.name).is_file():
        return "v2", ctx.ensure(V2)
    print("[note] the version-2 archive mopg7.zip is not in the cache; using the revised public release and the "
          "authors' recorded crop boxes (see the docstring of this script)", flush=True)
    return "revised", ctx.ensure(REVISED)


def crops_v2(archive: Path):
    """{crop path: (image member, box)} of both sites, recomputed from the version-2 YOLO labels."""
    out = {}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        members = set(names)
        images = [n for n in names if n.startswith("images/") and not n.endswith("/")]
        for prefix, task in SITES:
            for n in images:
                label = "labels_yolo/" + n.split("/", 1)[1].rsplit(".", 1)[0] + ".txt"
                if not (stem(n).startswith(prefix) and label in members):
                    continue
                key = seeded_sha1(n)[:12]
                for k, box in yolo_crops(z, n, label, NAMES, KEEP, 0.25):
                    out[f"{task}/{key}_{k:02d}.jpg"] = (n, box)
    return out


def plan(ctx, wanted, raw):
    release, archive = raw
    jobs = {}
    if release == "v2":
        for path, (member, box) in crops_v2(archive).items():
            if path in wanted:
                jobs[path] = (("zip", str(archive), member), "jpeg8", box)
        return jobs
    by_name = {}
    for n in zip_names(archive):
        if n.startswith("images/") and not n.endswith("/"):
            by_name.setdefault(n.rsplit("/", 1)[-1], n)
    with gzip.open(CROP_TABLE, "rt", newline="") as handle:
        for row in csv.DictReader(handle):
            member = by_name.get(row["image"].rsplit("/", 1)[-1])
            if row["path"] in wanted and member is not None:
                jobs[row["path"]] = (("zip", str(archive), member), "jpeg8", tuple(int(v) for v in row["box"].split(",")))
    ctx.report.warn(f"MOPG-7: revised release used; {len(jobs)}/{len(wanted)} crops can be cut from it, and crops of "
                    "re-encoded radiographs differ slightly from the paper's images")
    return jobs


def export_crop_table(archive: Path, manifests: Path) -> None:
    """Maintainers: write source_maps/mopg7_crops.csv.gz from the version-2 archive (only manifest crops)."""
    from _common import manifest_paths
    wanted = manifest_paths(manifests, INFO.tasks)
    rows = sorted((p, m, ",".join(map(str, b))) for p, (m, b) in crops_v2(archive).items() if p in wanted)
    assert len(rows) == len(wanted), (len(rows), len(wanted))
    with open(CROP_TABLE, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
        handle.write(("path,image,box\n" + "".join(f"{p},{m},\"{b}\"\n" for p, m, b in rows)).encode())
    print(f"wrote {len(rows)} rows to {CROP_TABLE}")


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--export-crop-table":
        from _common import MANIFESTS
        export_crop_table(Path(sys.argv[2]), MANIFESTS)
    else:
        raise SystemExit(main())
