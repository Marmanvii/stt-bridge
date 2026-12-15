#!/usr/bin/env python3
"""Pre-download a Hugging Face model and write progress as JSON.

Usage: download.py <repo_id> <progress.json>

The supervisor polls the progress file while this runs. Only files not
already in the local cache count toward the total, so a model that is
partly cached reports progress for the bytes that still need to download.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from tqdm.auto import tqdm as base_tqdm

model = ""
progress_path = Path(".")
state = {"downloaded": 0, "total": 0, "file": ""}
last_write = 0.0


def write(force: bool = False) -> None:
    global last_write
    now = time.monotonic()
    if not force and now - last_write < 0.25:
        return
    last_write = now
    tmp = progress_path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(state))
        os.replace(tmp, progress_path)
    except OSError:
        pass


class Quiet(base_tqdm):
    """Silent bar: keeps tqdm's counters, suppresses terminal output."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("name", None)
        kwargs["disable"] = False
        kwargs["file"] = open(os.devnull, "w")
        super().__init__(*args, **kwargs)
        self._bytes_bar = False

    def display(self, msg=None, pos=None):
        pass


class Progress(Quiet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bytes_bar = self.unit == "B" and "Reconstructing" in (self.desc or "")

    def update(self, n=1):
        result = super().update(n)
        if getattr(self, "_bytes_bar", False):
            state["downloaded"] = int(self.n)
            write()
        return result

    def refresh(self, *args, **kwargs):
        if getattr(self, "_bytes_bar", False):
            state["downloaded"] = int(self.n)
            write()
        return super().refresh(*args, **kwargs)


def main() -> int:
    global model, progress_path
    if len(sys.argv) < 3:
        return 2
    model = sys.argv[1]
    progress_path = Path(sys.argv[2])
    if not model or "/" not in model or model.startswith("."):
        return 0
    if Path(model).exists():
        return 0

    try:
        infos = snapshot_download(model, dry_run=True, tqdm_class=Quiet)
    except Exception:
        # No metadata access: accept a complete local cache, otherwise try
        # downloading without progress and let the bridge load on first use.
        try:
            snapshot_download(model, local_files_only=True)
            return 0
        except Exception:
            pass
        try:
            snapshot_download(model)
            return 0
        except Exception:
            return 1

    pending = sum((info.file_size or 0) for info in infos if not info.is_cached)
    if pending <= 0:
        return 0
    state["total"] = pending
    write(True)
    try:
        snapshot_download(model, tqdm_class=Progress, max_workers=8)
    except Exception:
        return 1
    state["downloaded"] = pending
    state["file"] = ""
    write(True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
