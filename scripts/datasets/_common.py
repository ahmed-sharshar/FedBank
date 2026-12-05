"""Shared helpers of the FedBank dataset scripts (download + preparation of the 25 IAMATA-25 sites).

Contract of every entry script in this directory:

* ``--data-root`` (default ``./data``) is the only place anything is written. Prepared images go to
  ``<data root>/IAMATA-25/<Task>/...`` (the ``image_root`` of ``manifests/iamata25``), raw downloads to
  ``<data root>/_downloads/<source>/`` (``--raw-dir`` points one script at an existing copy instead).
* Only the images listed in ``manifests/iamata25`` are prepared. The manifests fix the 25 tasks, their classes and the
  train/test membership; nothing is split or sampled here.
* Every step is idempotent: a verified download leaves a ``<file>.verified`` receipt, existing prepared images are
  never rewritten, and a source whose images are all present is skipped without touching the network.
* Sources that need a login or a licence click-through are never replaced by a silent substitute. The script
  prints the official page and the exact file to place where, records the source as *manual*, and continues; the
  summary lists every open item and the exit status stays non-zero until nothing is missing.
* Credentials are never read, printed or stored here. Kaggle goes through the user's own ``kaggle`` CLI set-up and
  Hugging Face through the user's own ``huggingface_hub`` login.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None          # large radiographs / OCT volumes are expected

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = REPO_ROOT / "manifests" / "iamata25"
SOURCE_MAPS = Path(__file__).resolve().parent / "source_maps"
IMAGE_ROOT = "IAMATA-25"
SEED = 20260904                        # seed of the hashed file names (same as the manifests' rank seed)
MAX_SHORT = 512                        # prepared images: shorter side at most 512 px, RGB JPEG quality 95
USER_AGENT = "FedBank-dataset-scripts (curl-compatible)"


class ManualDownload(Exception):
    """A source the user must fetch by hand (licence, login, withdrawn record)."""


class DownloadError(Exception):
    """A download or verification step that failed."""


# --------------------------------------------------------------------------- naming


def seeded_sha1(*parts) -> str:
    """sha1 of '<seed>:<part>:...' (hashed file names of GastroVision, OLIVES and the dental crops)."""
    return hashlib.sha1(":".join(map(str, (SEED,) + parts)).encode()).hexdigest()


def medicl_name(source_id: str, extension: str) -> str:
    """MediCL-style file name: first 20 hex digits of sha256(source id) + extension.

    The source id is '<archive>::<member>' or '<archive>::<inner zip>::<member>', with <archive> relative to the
    authors' MediCL root (e.g. 'BUS-BRA/BUSBRA.zip'); it is a fixed string, independent of where the archive is kept.
    """
    return hashlib.sha256(source_id.encode()).hexdigest()[:20] + extension


# --------------------------------------------------------------------------- reporting


@dataclass
class Report:
    """Collects per-source outcomes and prints one summary at the end."""

    name: str
    done: list = field(default_factory=list)
    manual: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"[warning] {message}", flush=True)

    def merge(self, other: "Report") -> None:
        for key in ("done", "manual", "failed", "warnings"):
            getattr(self, key).extend(getattr(other, key))

    def summary(self) -> int:
        print(f"\n===== {self.name}: summary =====")
        print(f"ready : {', '.join(self.done) or '-'}")
        for message in self.warnings:
            print(f"warning: {message}")
        for name, message in self.manual:
            print(f"MANUAL: {name}\n" + "\n".join("    " + line for line in message.splitlines()))
        for name, message in self.failed:
            print(f"FAILED: {name}: {message}")
        if self.manual or self.failed:
            print("Re-run after resolving the items above; finished work is skipped.")
            return 1
        return 0


def manual_instructions(what: str, url: str, destination: Path, note: str = "") -> ManualDownload:
    lines = [f"Download {what} from:", f"  {url}", "and place it at:", f"  {destination}"]
    if note:
        lines.append(note)
    return ManualDownload("\n".join(lines))


# --------------------------------------------------------------------------- arguments and context


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"),
                        help="dataset root (default: ./data); images go to <data-root>/IAMATA-25")
    parser.add_argument("--downloads", type=Path, default=None,
                        help="parent of the per-source download caches (default: <data-root>/_downloads)")
    parser.add_argument("--manifests", type=Path, default=MANIFESTS,
                        help="IAMATA-25 manifests (default: <repo>/manifests/iamata25); only the images they list are prepared")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="parallel image workers (default: min(8, CPUs))")
    parser.add_argument("--remove-archives", action="store_true",
                        help="delete this source's download cache once all its images are prepared")
    return parser


def source_parser(description: str) -> argparse.ArgumentParser:
    parser = base_parser(description)
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="use the raw files already in this directory (same file names as the download cache) "
                             "instead of <downloads>/<source>")
    return parser


@dataclass
class Context:
    key: str
    data_root: Path
    cache: Path
    out: Path
    manifests: Path
    workers: int
    report: Report
    own_cache: bool                    # False when --raw-dir points at the user's own files (never deleted)

    def ensure(self, remote: "Remote") -> Path:
        return ensure(remote, self.cache / remote.name, self.report)


@dataclass(frozen=True)
class Remote:
    """One raw file of a source, stored as <cache>/<name>.

    ``strict=False`` marks bundles that the host regenerates on request (Mendeley 'download all' ZIPs, Kaggle
    mirrors): a checksum mismatch is then only a warning, and the per-image checksums decide.
    """

    name: str
    url: str = ""
    md5: str | None = None
    size: int | None = None
    strict: bool = True
    sha256: str | None = None
    kaggle: str = ""                   # Kaggle dataset slug (owner/name)
    gdrive: str = ""                   # Google Drive file id (fallback when ``url`` fails)
    page: str = ""                     # human-readable page for manual instructions


# --------------------------------------------------------------------------- manifests


def read_csv_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def stream_tasks(manifests: Path = MANIFESTS) -> list[dict]:
    return json.loads((manifests / "stream.json").read_text())["tasks"]


def manifest_paths(manifests: Path, tasks: Iterable[str]) -> dict[str, str]:
    """{manifest path: 'train'|'test'} of every image of the given tasks."""
    tasks = set(tasks)
    out = {}
    for task in stream_tasks(manifests):
        if task["name"] in tasks:
            for side in ("train", "test"):
                for row in read_csv_gz(manifests / task[side]):
                    out[row["path"]] = side
    missing = tasks - {t["name"] for t in stream_tasks(manifests)}
    if missing:
        raise ValueError(f"tasks not in {manifests / 'stream.json'}: {sorted(missing)}")
    return out


def read_checksums(manifests: Path) -> dict[str, str]:
    path = manifests / "checksums.csv.gz"
    return {row["path"]: row["md5"] for row in read_csv_gz(path)} if path.is_file() else {}


# --------------------------------------------------------------------------- downloads


def file_digest(path: Path, algorithm: str = "md5") -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _receipt(path: Path) -> Path:
    return path.with_name(path.name + ".verified")


def is_verified(path: Path) -> bool:
    receipt = _receipt(path)
    if not (path.is_file() and receipt.is_file()):
        return False
    return json.loads(receipt.read_text()).get("size") == path.stat().st_size


def verify(path: Path, remote: Remote, report: Report | None = None) -> None:
    """Check size and md5, then write the ``.verified`` receipt next to the file."""
    size = path.stat().st_size
    problems = []
    if remote.size is not None and size != remote.size:
        problems.append(f"size {size} != {remote.size}")
    digests = {}
    for algorithm in ("md5", "sha256"):
        expected = getattr(remote, algorithm)
        if expected:
            print(f"[verify] {algorithm} of {path.name} ({size / 1e9:.2f} GB)", flush=True)
            digests[algorithm] = file_digest(path, algorithm)
            if digests[algorithm] != expected:
                problems.append(f"{algorithm} {digests[algorithm]} != {expected}")
    if problems:
        message = f"{path.name}: " + "; ".join(problems)
        if remote.strict:
            raise DownloadError(message)
        message += " (host-generated bundle; the per-image checksums decide)"
        if report is not None:
            report.warn(message)
        else:
            print(f"[warning] {message}")
    receipt = _receipt(path)
    try:
        receipt.write_text(json.dumps(dict(size=size, **digests)) + "\n")
    except OSError:
        pass                           # read-only raw dir: verification is simply repeated next time


def curl(url: str, partial: Path) -> bool:
    """Resumable download with curl into ``partial``; True on success."""
    if shutil.which("curl") is None:
        raise DownloadError("curl is required for downloads")
    print(f"[download] {url}\n        -> {partial.with_name(partial.name[:-len('.part')])}", flush=True)
    command = ["curl", "--fail", "--location", "--retry", "8", "--retry-delay", "10", "--connect-timeout", "30",
               "--continue-at", "-", "--output", str(partial), url]
    return subprocess.run(command).returncode == 0


def ensure(remote: Remote, destination: Path, report: Report | None = None) -> Path:
    """Make sure ``destination`` holds the verified file; download it when the source allows it."""
    if is_verified(destination):
        print(f"[skip] {destination} (verified)")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():                      # placed by hand or by an earlier run without receipt
        verify(destination, remote, report)
        return destination
    partial = destination.with_name(destination.name + ".part")
    complete = remote.size is not None and partial.is_file() and partial.stat().st_size == remote.size
    ok = complete
    if not ok and remote.kaggle:
        ok = _kaggle(remote.kaggle, partial)
    if not ok and remote.url:
        ok = curl(remote.url, partial)
    if not ok and remote.gdrive:
        ok = _gdrive(remote.gdrive, partial)
    if not ok:
        page = remote.page or remote.url or (f"https://www.kaggle.com/datasets/{remote.kaggle}" if remote.kaggle else "")
        note = ""
        if remote.kaggle:
            note = ("Kaggle: install the Kaggle CLI (pip install kaggle) and set up your own API token as described "
                    "at https://www.kaggle.com/docs/api, accept the dataset's terms on its page, and re-run; or "
                    "download the ZIP in the browser and save it under the name above.")
        raise manual_instructions(f"'{remote.name}'", page, destination, note)
    try:
        verify(partial, remote, report)
    except DownloadError:
        partial.unlink()                           # corrupt: the next run starts from scratch
        raise
    partial.replace(destination)
    _receipt(partial).replace(_receipt(destination))
    return destination


def _kaggle(slug: str, partial: Path) -> bool:
    """Kaggle dataset ZIP through the user's own ``kaggle`` CLI (it reads its own token; nothing is read here)."""
    if shutil.which("kaggle") is None:
        print(f"[kaggle] the kaggle CLI is not installed; cannot fetch {slug} automatically")
        return False
    with tempfile.TemporaryDirectory(dir=partial.parent) as tmp:
        print(f"[download] kaggle datasets download -d {slug}", flush=True)
        if subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", tmp]).returncode != 0:
            return False
        archives = list(Path(tmp).glob("*.zip"))
        if len(archives) != 1:
            return False
        shutil.move(str(archives[0]), partial)
    return True


def _gdrive(file_id: str, partial: Path) -> bool:
    try:
        import gdown
    except ImportError:
        print("[gdrive] gdown is not installed (pip install gdown)")
        return False
    print(f"[download] Google Drive {file_id} (gdown)", flush=True)
    try:
        return bool(gdown.download(id=file_id, output=str(partial), quiet=False, resume=True)) and partial.is_file()
    except Exception as exc:                       # gdown raises several types for quota / permission pages
        print(f"gdown: {exc}")
        return False


def http_get(url: str, retries: int = 5) -> bytes:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except Exception:                          # network hiccup: back off and retry
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_many(items: list[tuple[str, Path]], workers: int = 8) -> int:
    """Download small files (url, destination) in a thread pool; existing files are skipped. Returns #new."""
    todo = [(u, p) for u, p in items if not p.is_file()]

    def one(item):
        url, path = item
        write_bytes(path, http_get(url))

    if todo:
        print(f"[download] {len(todo)} files ({len(items) - len(todo)} already present)", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for k, _ in enumerate(pool.map(one, todo), 1):
                if k % 500 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
    return len(todo)


def extract_member(archive: Path, member: str, destination: Path, remote: Remote | None = None,
                   report: Report | None = None) -> Path:
    """Copy one member of a ZIP to ``destination`` (verified with ``remote`` when given)."""
    if is_verified(destination) or (remote is None and destination.is_file()):
        return destination
    if destination.is_file() and remote is not None:
        verify(destination, remote, report)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    print(f"[extract] {archive.name}::{member} -> {destination}", flush=True)
    with zipfile.ZipFile(archive) as z, z.open(member) as source, open(partial, "wb") as target:
        shutil.copyfileobj(source, target, 16 << 20)
    if remote is not None:
        verify(partial, remote, report)
        _receipt(partial).replace(_receipt(destination))
    partial.replace(destination)
    return destination


# --------------------------------------------------------------------------- image conversion

# A job is a picklable tuple (destination path relative to <data root>/IAMATA-25, source, operation, box):
#   source    ("zip", archive path, member) | ("file", path)
#   operation "jpeg"   EXIF-rotate, RGB, shorter side <= 512 (bicubic), JPEG quality 95
#             "jpeg8"  as "jpeg", but 16-bit / float greyscale is first windowed to 8 bit (0.5-99.5 percentiles)
#                      and the optional pixel box (left, top, right, bottom) is cropped after the EXIF rotation
#             "copy"   the source bytes unchanged
#             "dicom"  DICOM -> 8-bit PNG (min-max scaled, MONOCHROME1 inverted)


def to_8bit(image: Image.Image) -> Image.Image:
    """16-bit / float greyscale -> 8 bit by the 0.5-99.5 percentile window; other modes unchanged."""
    if image.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(image, dtype=np.float64)
        lo, hi = np.percentile(a, [0.5, 99.5])
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
        image = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
    return image


def dicom_to_png(raw: bytes) -> bytes:
    """Min-max scale a chest DICOM to 8 bit (inverting MONOCHROME1); PNG with zlib level 1."""
    import pydicom

    dataset = pydicom.dcmread(io.BytesIO(raw))
    pixels = dataset.pixel_array.astype(np.float32)
    pixels = (pixels - pixels.min()) / max(float(pixels.max() - pixels.min()), 1.0)
    if dataset.PhotometricInterpretation == "MONOCHROME1":
        pixels = 1 - pixels
    buffer = io.BytesIO()
    Image.fromarray(np.rint(pixels * 255).astype(np.uint8)).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def write_bytes(path: Path, payload: bytes) -> None:
    """Atomic write: an interrupted run never leaves a truncated file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


_ZIPS: dict = {}


def open_zip(path) -> zipfile.ZipFile:
    """One ZipFile per (process, archive): a handle inherited through fork would share its file offset."""
    key = (os.getpid(), str(path))
    if key not in _ZIPS:
        _ZIPS[key] = zipfile.ZipFile(path)
    return _ZIPS[key]


def _read(source) -> bytes:
    if source[0] == "zip":
        return open_zip(source[1]).read(source[2])
    if source[0] == "file":
        return Path(source[1]).read_bytes()
    raise ValueError(source)


def _run_job(job) -> str:
    destination, source, operation, box, out = job
    target = Path(out) / destination
    if target.exists():
        return destination
    raw = _read(source)
    if operation == "copy":
        write_bytes(target, raw)
        return destination
    if operation == "dicom":
        write_bytes(target, dicom_to_png(raw))
        return destination
    image = Image.open(io.BytesIO(raw))
    if operation == "jpeg8":
        image = to_8bit(image)
    image = ImageOps.exif_transpose(image)
    if box is not None:
        image = image.crop(box)
    image = image.convert("RGB")
    w, h = image.size
    s = min(w, h)
    if s > MAX_SHORT:
        image = image.resize((round(w * MAX_SHORT / s), round(h * MAX_SHORT / s)), Image.BICUBIC)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    image.save(temporary, "JPEG", quality=95)
    os.replace(temporary, target)
    return destination


def run_jobs(jobs: dict[str, tuple], out: Path, workers: int) -> int:
    """jobs: {destination: (source, operation, box)}; skips existing files. Returns the number written."""
    todo = [(d, s, op, box, str(out)) for d, (s, op, box) in sorted(jobs.items()) if not (out / d).exists()]
    if not todo:
        return 0
    # archive order keeps the reads sequential
    todo.sort(key=lambda j: (j[1][1], j[1][2] if len(j[1]) > 2 else "", j[0]))
    print(f"[prepare] writing {len(todo)} images ({len(jobs) - len(todo)} already present)", flush=True)
    done = 0
    if workers <= 1:
        for job in todo:
            _run_job(job)
            done += 1
    else:
        with ProcessPoolExecutor(workers) as pool:
            for _ in pool.map(_run_job, todo, chunksize=8):
                done += 1
                if done % 2000 == 0:
                    print(f"  {done}/{len(todo)}", flush=True)
    return done


# --------------------------------------------------------------------------- checks


def check_outputs(out: Path, wanted: Iterable[str], checksums: dict[str, str], report: Report, label: str,
                  digest: bool = True, fail_missing: bool = True) -> tuple[int, int, int]:
    """Presence (and md5) of the prepared images. Returns (present, md5 identical, md5 different)."""
    wanted = sorted(wanted)
    present = [p for p in wanted if (out / p).is_file()]
    same = differ = 0
    differing = []
    if digest and checksums:
        def md5(p):
            return file_digest(out / p)
        with ThreadPoolExecutor(8) as pool:
            for p, value in zip(present, pool.map(md5, present)):
                if checksums.get(p) == value:
                    same += 1
                else:
                    differ += 1
                    differing.append(p)
    print(f"[check] {label}: {len(present)}/{len(wanted)} images present"
          + (f", md5 identical {same}/{len(present)}" if digest and checksums else ""))
    if differ:
        report.warn(f"{label}: {differ} prepared images differ byte-wise from the authors' files, e.g. "
                    f"{differing[:2]} (another Pillow / libjpeg build re-encodes slightly differently; see DATASETS.md)")
    if len(present) < len(wanted) and fail_missing:
        missing = [p for p in wanted if not (out / p).is_file()]
        report.failed.append((label, f"{len(missing)} manifest images missing, e.g. {missing[:3]}"))
    return len(present), same, differ


# --------------------------------------------------------------------------- one source


@dataclass(frozen=True)
class Info:
    key: str                           # cache directory name under <downloads>
    title: str
    tasks: tuple
    page: str
    licence: str
    citation: str
    note: str = ""


def run(info: Info, fetch: Callable[[Context], object], plan: Callable[[Context, dict, object], dict],
        argv: list[str] | None = None, report: Report | None = None) -> int:
    """Download (fetch) and prepare (plan -> jobs) one source; returns the exit status."""
    args = source_parser(f"{info.title}: download and prepare the IAMATA-25 tasks {', '.join(info.tasks)}").parse_args(argv)
    own_report = report is None
    report = report or Report(info.title)
    downloads = args.downloads or args.data_root / "_downloads"
    ctx = Context(info.key, args.data_root, args.raw_dir or downloads / info.key, args.data_root / IMAGE_ROOT,
                  args.manifests, args.workers, report, own_cache=args.raw_dir is None)
    print(f"\n=== {info.title}: {', '.join(info.tasks)}")
    print(f"    source : {info.page}\n    licence: {info.licence}\n    cite   : {info.citation}")
    if info.note:
        print(f"    note   : {info.note}")
    wanted = manifest_paths(args.manifests, info.tasks)
    checksums = read_checksums(args.manifests)
    blocked, failed_before = False, len(report.failed)
    if all((ctx.out / p).is_file() for p in wanted):
        print(f"[skip] all {len(wanted)} images present under {ctx.out}")
    else:
        try:
            raw = fetch(ctx)
            jobs = plan(ctx, wanted, raw)
            unknown = set(jobs) - set(wanted)
            if unknown:
                raise ValueError(f"plan produced paths outside the manifests, e.g. {sorted(unknown)[:3]}")
            missing = sorted(set(wanted) - set(jobs))
            if missing:
                report.failed.append((info.title, f"{len(missing)} manifest images have no source in the "
                                                  f"downloaded files, e.g. {missing[:3]}"))
            run_jobs(jobs, ctx.out, args.workers)
        except ManualDownload as exc:
            blocked = True
            report.manual.append((info.title, str(exc)))
            print(f"[manual] {info.title}\n{exc}", flush=True)
        except (DownloadError, OSError, ValueError, KeyError, zipfile.BadZipFile,
                subprocess.CalledProcessError) as exc:
            report.failed.append((info.title, f"{type(exc).__name__}: {exc}"))
            print(f"[failed] {info.title}: {exc}", flush=True)
    present, _, _ = check_outputs(ctx.out, wanted, checksums, report, info.title,
                                  fail_missing=not blocked and len(report.failed) == failed_before)
    if present == len(wanted) and len(report.failed) == failed_before:
        report.done.append(info.title)
        if args.remove_archives and ctx.own_cache and ctx.cache.is_dir():
            print(f"[remove] {ctx.cache}")
            shutil.rmtree(ctx.cache)
    return report.summary() if own_report else (0 if present == len(wanted) else 1)


def zip_names(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return z.namelist()


def stem(name: str) -> str:
    return Path(name).stem


def yolo_crops(z: zipfile.ZipFile, image_member: str, label_member: str, names: list[str], keep: dict,
               margin: float = 0.25):
    """Tooth-level crop boxes of one YOLO-labelled panoramic radiograph: yields (line index k, pixel box).

    Box = the YOLO box enlarged by ``margin`` x its width / height on every side, clipped to the image (size read
    from the image header); lines of other classes and boxes under 16 px are skipped. The line index k (counted
    over all lines of the label file) is part of the crop's file name.
    """
    with Image.open(io.BytesIO(z.read(image_member))) as image:
        W, H = image.size
    for k, line in enumerate(z.read(label_member).decode().split("\n")):
        f = line.split()
        if len(f) != 5 or names[int(f[0])] not in keep:
            continue
        cx, cy, bw, bh = (float(x) for x in f[1:])
        x0, x1 = (cx - bw / 2 - margin * bw) * W, (cx + bw / 2 + margin * bw) * W
        y0, y1 = (cy - bh / 2 - margin * bh) * H, (cy + bh / 2 + margin * bh) * H
        box = (max(0, round(x0)), max(0, round(y0)), min(W, round(x1)), min(H, round(y1)))
        if box[2] - box[0] < 16 or box[3] - box[1] < 16:
            continue
        yield k, box
