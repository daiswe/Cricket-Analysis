#!/usr/bin/env python3
"""Download cricket example MP4s from scoredata.me into examples/videos/."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "examples" / "videos"
SCOREDATA_BASE = "https://scoredata.me/cricket"
_HASH_RE = re.compile(r"^[0-9a-f]{40}\.mp4$", re.I)


def _resolve_url(item: str) -> tuple[str, str]:
    """Return (url, output_filename)."""
    item = item.strip()
    if item.startswith("http://") or item.startswith("https://"):
        name = Path(item.rstrip("/").split("?")[0]).name
        if not name.endswith(".mp4"):
            raise ValueError(f"Expected .mp4 URL, got: {item}")
        return item, name

    name = item if item.endswith(".mp4") else f"{item}.mp4"
    if not _HASH_RE.match(name):
        raise ValueError(f"Expected 40-char hex hash or full URL, got: {item}")
    return f"{SCOREDATA_BASE}/{name}", name


def download(url: str, dest: Path, *, force: bool = False) -> Path:
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        print(f"skip (exists): {dest}")
        return dest

    req = Request(url, headers={"User-Agent": "cricket-example-downloader/1.0"})
    print(f"downloading: {url}")
    print(f"       -> {dest}")
    try:
        with urlopen(req, timeout=120) as resp:
            data = resp.read()
    except HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {url}") from e
    except URLError as e:
        raise SystemExit(f"network error: {e.reason}") from e

    dest.write_bytes(data)
    print(f"saved {len(data):,} bytes")
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download scoredata.me cricket videos into examples/videos/."
    )
    parser.add_argument(
        "items",
        nargs="+",
        help="Full URL, bare hash, or hash.mp4 (e.g. 2652dd8e45d7cbb0a0022c65177eccb346c5e97f)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Destination directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args(argv)

    for item in args.items:
        try:
            url, name = _resolve_url(item)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        download(url, args.output_dir / name, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
