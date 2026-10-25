#!/bin/bash
set -euo pipefail

BASE_URL="${BASE_URL:-https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x4-play-100m-v0/}"
OUT_DIR="${OUT_DIR:-$HOME/.ogbench/data/puzzle-4x4-play-100m-v0}"
PARALLEL="${PARALLEL:-4}"
TMP_LIST="$(mktemp)"
trap 'rm -f "$TMP_LIST"' EXIT

mkdir -p "$OUT_DIR"

python - "$BASE_URL" >"$TMP_LIST" <<'PY'
import re
import sys
import urllib.request

base = sys.argv[1]
html = urllib.request.urlopen(base, timeout=60).read().decode("utf-8", errors="ignore")
names = sorted(set(re.findall(r'href="([^"]+\.npz)"', html)))
for name in names:
    print(base + name)
PY

count=$(wc -l <"$TMP_LIST" | tr -d ' ')
echo "base_url=$BASE_URL"
echo "out_dir=$OUT_DIR"
echo "parallel=$PARALLEL"
echo "file_count=$count"

download_pass() {
  python - "$TMP_LIST" "$OUT_DIR" "$PARALLEL" <<'PY'
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

list_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
parallel = int(sys.argv[3])
urls = [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
required_members = {"observations.npy", "actions.npy", "terminals.npy"}
staging_dir = out_dir / ".staging"
marker_dir = out_dir / ".validated"

staging_dir.mkdir(parents=True, exist_ok=True)
marker_dir.mkdir(parents=True, exist_ok=True)


def marker_path(path: Path) -> Path:
    return marker_dir / f"{path.name}.ok"


def marker_matches(path: Path) -> bool:
    marker = marker_path(path)
    if not path.exists() or not marker.exists():
        return False
    try:
        size_s, mtime_s = marker.read_text().strip().split("\t", 1)
        stat = path.stat()
        return int(size_s) == stat.st_size and int(mtime_s) == stat.st_mtime_ns
    except Exception:
        return False


def write_marker(path: Path) -> None:
    stat = path.stat()
    marker_path(path).write_text(f"{stat.st_size}\t{stat.st_mtime_ns}\n")


def clear_marker(path: Path) -> None:
    marker = marker_path(path)
    if marker.exists():
        marker.unlink()


def is_valid_npz(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if not required_members.issubset(names):
                return False
            return zf.testzip() is None
    except Exception:
        return False

def fetch(url: str) -> int:
    name = url.rsplit("/", 1)[-1]
    final_path = out_dir / name
    part_path = staging_dir / f"{name}.part"

    if marker_matches(final_path):
        return 0

    if final_path.exists():
        if is_valid_npz(final_path):
            write_marker(final_path)
            return 0
        print(f"WARN removing_invalid={final_path}", file=sys.stderr, flush=True)
        final_path.unlink()
        clear_marker(final_path)

    cmd = [
        "wget",
        "-c",
        "-nv",
        "--tries=20",
        "--waitretry=5",
        "-O",
        str(part_path),
        url,
    ]
    completed = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
    if completed.returncode != 0:
        print(f"WARN failed={url} code={completed.returncode}", file=sys.stderr, flush=True)
        return completed.returncode

    if not is_valid_npz(part_path):
        print(f"WARN invalid_partial={part_path}", file=sys.stderr, flush=True)
        clear_marker(final_path)
        return 1

    os.replace(part_path, final_path)
    write_marker(final_path)
    return 0

with ThreadPoolExecutor(max_workers=parallel) as pool:
    list(pool.map(fetch, urls))
PY
}

count_valid_files() {
  python - "$TMP_LIST" "$OUT_DIR" <<'PY'
import sys
from pathlib import Path

list_path = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
marker_dir = out_dir / ".validated"
count = 0

for url in [line.strip() for line in list_path.read_text().splitlines() if line.strip()]:
    name = url.rsplit("/", 1)[-1]
    path = out_dir / name
    marker = marker_dir / f"{name}.ok"
    if not path.exists() or not marker.exists():
        continue
    try:
        size_s, mtime_s = marker.read_text().strip().split("\t", 1)
        stat = path.stat()
        if int(size_s) == stat.st_size and int(mtime_s) == stat.st_mtime_ns:
            count += 1
    except Exception:
        continue

print(count)
PY
}

pass_idx=0
while true; do
  pass_idx=$((pass_idx + 1))
  before=$(count_valid_files | tr -d ' ')
  echo "pass=$pass_idx before_files=$before"
  download_pass
  after=$(count_valid_files | tr -d ' ')
  echo "pass=$pass_idx after_files=$after"
  if [ "$after" -ge "$count" ]; then
    echo "download_complete files=$after"
    break
  fi
  if [ "$after" -le "$before" ]; then
    sleep 30
  else
    sleep 5
  fi
done
