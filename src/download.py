"""Download ESTA demos from GitHub.

ESTA filenames are UUIDs, so a file's map is unknown until it is opened.
`manifest` reads only the first few KB of every file (HTTP range request plus
partial xz decompression) and records its map, so `fetch` can download whole
files for one map only.

    python -m src.download manifest
    python -m src.download fetch --map inferno --subset lan --n 3 --seed 0

`fetch` shuffles the candidate files with `--seed` and takes the first `--n`,
so with the same seed and subset a larger n always contains a smaller n.
"""
from __future__ import annotations

import argparse
import csv
import json
import lzma
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "pnxenopoulos/esta"
BRANCH = "main"
TREE_URL = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"
RAW_DIR = Path("data/raw")
MANIFEST = RAW_DIR / "manifest.csv"
HEAD_BYTES = 8192
USER_AGENT = "cs-round-forecast-downloader"

HEADER_FIELDS = {
    "clientName": "client_name",
    "mapName": "map_name",
    "tickRate": "tick_rate",
    "playbackTicks": "playback_ticks",
}
_FIELD_RE = {
    key: re.compile(rf'"{key}":\s*("(?:[^"\\]|\\.)*"|-?\d+)') for key in HEADER_FIELDS
}
MANIFEST_COLUMNS = ["subset", "demo_id", "path", "size_bytes", *HEADER_FIELDS.values()]


def _get(url: str, max_bytes: int | None = None, retries: int = 4) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if max_bytes is not None:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read(max_bytes) if max_bytes is not None else resp.read()
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"failed to fetch {url}: {exc}") from exc
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def list_remote_files() -> list[tuple[str, int]]:
    tree = json.loads(_get(TREE_URL))
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree listing was truncated")
    return sorted(
        (item["path"], item["size"])
        for item in tree["tree"]
        if item["type"] == "blob" and item["path"].endswith(".json.xz")
    )


def read_header(path: str) -> dict:
    raw = _get(RAW_URL + path, max_bytes=HEAD_BYTES)
    text = lzma.LZMADecompressor().decompress(raw).decode("utf-8", "replace")
    header = {}
    for key, column in HEADER_FIELDS.items():
        match = _FIELD_RE[key].search(text)
        header[column] = json.loads(match.group(1)) if match else None
    return header


def build_manifest(workers: int) -> None:
    files = list_remote_files()
    print(f"{len(files)} demo files listed; reading headers...", file=sys.stderr)

    def row(item: tuple[str, int]) -> dict:
        path, size = item
        _, subset, filename = path.split("/")
        return {
            "subset": subset,
            "demo_id": filename.removesuffix(".json.xz"),
            "path": path,
            "size_bytes": size,
            **read_header(path),
        }

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(row, files), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"  {i}/{len(files)}", file=sys.stderr)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    missing = sum(r["map_name"] is None for r in rows)
    print(f"wrote {MANIFEST} ({len(rows)} rows, {missing} without a map name)", file=sys.stderr)


def local_path(manifest_path: str) -> Path:
    # manifest paths look like "data/lan/<uuid>.json.xz"
    return RAW_DIR / Path(manifest_path).relative_to("data")


def select(map_name: str, subset: str, n: int | None, seed: int) -> list[dict]:
    with MANIFEST.open() as f:
        rows = list(csv.DictReader(f))
    target = map_name if map_name.startswith("de_") else f"de_{map_name}"
    rows = [
        r for r in rows
        if r["map_name"] == target and (subset == "all" or r["subset"] == subset)
    ]
    rows.sort(key=lambda r: r["path"])
    random.Random(seed).shuffle(rows)
    return rows if n is None else rows[:n]


def fetch(map_name: str, subset: str, n: int | None, seed: int, workers: int) -> None:
    if not MANIFEST.exists():
        sys.exit(f"{MANIFEST} not found; run `python -m src.download manifest` first")
    rows = select(map_name, subset, n, seed)
    total_mb = sum(int(r["size_bytes"]) for r in rows) / 1e6
    print(f"{len(rows)} files selected ({total_mb:.1f} MB)", file=sys.stderr)

    def download(r: dict) -> str:
        dest = local_path(r["path"])
        size = int(r["size_bytes"])
        if dest.exists() and dest.stat().st_size == size:
            return f"skip {dest}"
        data = _get(RAW_URL + r["path"])
        if len(data) != size:
            raise RuntimeError(f"{r['path']}: got {len(data)} bytes, expected {size}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        return f"ok   {dest}"

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for msg in pool.map(download, rows):
            print(msg, file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_man = sub.add_parser("manifest", help="index every remote file by map")
    p_man.add_argument("--workers", type=int, default=8)

    p_fetch = sub.add_parser("fetch", help="download demos for one map")
    p_fetch.add_argument("--map", required=True, help="e.g. inferno or de_inferno")
    p_fetch.add_argument("--subset", choices=["lan", "online", "all"], default="all")
    p_fetch.add_argument("--n", type=int, default=None, help="number of files (default: all)")
    p_fetch.add_argument("--seed", type=int, default=0)
    p_fetch.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    if args.cmd == "manifest":
        build_manifest(args.workers)
    else:
        fetch(args.map, args.subset, args.n, args.seed, args.workers)


if __name__ == "__main__":
    main()
