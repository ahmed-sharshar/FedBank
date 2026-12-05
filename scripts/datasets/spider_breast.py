#!/usr/bin/env python3
"""SPIDER-breast (HistAI), central 224-px patches at 20x: task SPIDER-breast (18 tissue classes).

Source: the Hugging Face dataset histai/SPIDER-breast (CC BY-NC 4.0, gated). It ships one tar archive split into
parts (spider-breast.tar.00, .01, ...; about 83 GB) holding images/ (central and context patches) and
metadata.json. The IAMATA-25 task uses the central patches of the official slide-level split, capped per class; the
selection is fixed by the manifests. The patches are copied byte for byte:
<data root>/IAMATA-25/SPIDER-breast/<patch name>.png.

Access (manual step, once): log in on huggingface.co, accept the dataset's terms on
https://huggingface.co/datasets/histai/SPIDER-breast, and log in locally with your own account
(`huggingface-cli login`, or the HF_TOKEN environment variable); huggingface_hub then authenticates the download
by itself. The script streams the tar parts in order and keeps only the patches the manifests list (about 1.1 GB);
nothing else is written to disk. If you already have the extracted archive (a folder with images/), pass it with
--raw-dir and nothing is downloaded.

    python scripts/datasets/spider_breast.py --data-root ./data
"""
from __future__ import annotations

import io
import os
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import Info, ManualDownload, manifest_paths, run, write_bytes  # noqa: E402

TASK = "SPIDER-breast"
REPO = "histai/SPIDER-breast"
INFO = Info(
    key="spider_breast", title="SPIDER-breast", tasks=(TASK,), page=f"https://huggingface.co/datasets/{REPO}",
    licence="CC BY-NC 4.0 (research use only; gated: accept the terms on Hugging Face)",
    citation="Nechaev et al. 2025, SPIDER: a comprehensive multi-organ supervised pathology dataset and baseline "
             "models, arXiv:2503.02876")


def access_instructions(cache: Path) -> ManualDownload:
    return ManualDownload(
        f"SPIDER-breast is a gated Hugging Face dataset. Once per account:\n"
        f"  1. log in on huggingface.co and accept the terms on https://huggingface.co/datasets/{REPO}\n"
        f"  2. log in locally with your own account: huggingface-cli login   (or set HF_TOKEN)\n"
        f"then re-run this script. Alternatively download and extract the archive yourself\n"
        f"  (cat spider-breast.tar.* | tar -xf -) and re-run with --raw-dir <folder that holds images/>,\n"
        f"or place the extracted images/ folder at:\n  {cache / 'images'}")


class PartStream(io.RawIOBase):
    """The concatenation of the tar parts, read sequentially over HTTP (one streamed GET per part)."""

    def __init__(self, urls, headers):
        self.urls, self.headers = list(urls), headers
        self.response = self.chunks = None
        self.buffer = b""

    def _next_part(self) -> bool:
        import requests
        if self.response is not None:
            self.response.close()
        if not self.urls:
            return False
        url = self.urls.pop(0)
        print(f"[stream] {url.rsplit('/', 1)[-1]}", flush=True)
        for attempt in range(5):
            try:
                self.response = requests.get(url, headers=self.headers, stream=True, timeout=120)
                self.response.raise_for_status()
                break
            except requests.RequestException as exc:
                if attempt == 4:
                    raise
                print(f"  retry {attempt + 1}: {exc}", flush=True)
                time.sleep(30)
        self.chunks = self.response.iter_content(1 << 22)
        return True

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self.buffer:
            chunk = next(self.chunks, None) if self.chunks is not None else None
            if chunk is None:
                if not self._next_part():
                    return 0
                continue
            self.buffer = chunk
        n = min(len(b), len(self.buffer))
        b[:n] = self.buffer[:n]
        self.buffer = self.buffer[n:]
        return n


def stream_patches(names: set[str], images: Path) -> None:
    """Stream the tar parts from Hugging Face and write the listed patches into ``images``."""
    try:
        import requests
        from huggingface_hub import HfApi, hf_hub_url
        from huggingface_hub.utils import build_hf_headers
    except ImportError:
        raise ManualDownload("pip install huggingface_hub   (needed to download SPIDER-breast), then re-run") from None
    headers = build_hf_headers()          # the user's own login, handled by huggingface_hub
    try:
        files = HfApi().list_repo_files(REPO, repo_type="dataset")
        parts = sorted(f for f in files if ".tar." in f)
        urls = [hf_hub_url(REPO, part, repo_type="dataset") for part in parts]
        probe = requests.get(urls[0], headers=dict(headers, Range="bytes=0-511"), timeout=60)
        if probe.status_code not in (200, 206):
            raise PermissionError(probe.status_code)
    except Exception:                     # gated (401 / 403), offline or no login
        raise access_instructions(images.parent) from None
    left = set(names)
    print(f"[stream] {len(parts)} tar parts of {REPO}; keeping {len(left)} central patches", flush=True)
    with tarfile.open(fileobj=io.BufferedReader(PartStream(urls, headers), 1 << 24), mode="r|") as tar:
        for member in tar:
            name = os.path.basename(member.name)
            if member.isfile() and name in left:
                write_bytes(images / name, tar.extractfile(member).read())
                left.discard(name)
                if len(left) % 1000 == 0:
                    print(f"  {len(names) - len(left)}/{len(names)} patches", flush=True)
                if not left:
                    break


def fetch(ctx):
    images = ctx.cache / "images"
    names = {Path(p).name for p in manifest_paths(ctx.manifests, INFO.tasks)}
    missing = {n for n in names if not (images / n).is_file()}
    if missing:
        stream_patches(missing, images)
    return images


def plan(ctx, wanted, images):
    return {p: (("file", str(images / Path(p).name)), "copy", None) for p in wanted if (images / Path(p).name).is_file()}


def main(argv=None, report=None):
    return run(INFO, fetch, plan, argv, report)


if __name__ == "__main__":
    raise SystemExit(main())
