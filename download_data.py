"""Download the Alibaba PAI GPU cluster trace (2020) tables used by this project.

Usage:
    python download_data.py                # downloads into data/raw/
    python download_data.py --data-dir /some/other/folder

Three of the seven trace tables are needed (about 150 MB compressed, 360 MB unpacked):
    pai_job_table        one row per job: user, final status, submission time
    pai_task_table       one row per task of a job: requested CPU / memory / GPU
    pai_group_tag_table  one row per job: repeated-job group, requested GPU model, workload

Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
License of the trace: CC BY 4.0. Every file is verified against the SHA-256 checksums
published in the trace README.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

PRIMARY_URL = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces/{name}.tar.gz"
# Mirror maintained by one of the trace authors; large archives are split into 30 MB parts.
MIRROR_URL = "https://raw.githubusercontent.com/qzweng/clusterdata-cluster-trace-gpu-v2020-data/main/{file}"
MIRROR_FILES = {
    "pai_job_table": ["pai_job_table.tar.gz.partaa", "pai_job_table.tar.gz.partab"],
    "pai_task_table": ["pai_task_table.tar.gz"],
    "pai_group_tag_table": ["pai_group_tag_table.tar.gz.partaa", "pai_group_tag_table.tar.gz.partab"],
}

# name -> (sha256 of the .tar.gz, sha256 of the extracted .csv)
TABLES = {
    "pai_job_table": (
        "5aad7f7caac501136d14ed6a48e40546f825d7b0617a3a4f337e2348fe0a6cb0",
        "379ecb3becaba347f44a53bf7eb53e54b185221b2a0338a3f828828d269ba96c",
    ),
    "pai_task_table": (
        "cd1d6dc3215d2a8607ccf6b6dd952b5db776df86926c73259fea7c1499ac40e5",
        "6954802b457305f8a9e480ef97c40060baee59649fd3adc62c5a1e048aa058de",
    ),
    "pai_group_tag_table": (
        "722fef30b7fb7aa50dabd79155614b5423a9d65cf45a9b26c590d57725423a14",
        "d23fcb56d88b2976fda4a62708d77b2a8c98635c4b443f100ed5553d4cd07fbe",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, target: Path, mode: str = "wb") -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "gpu-job-failure-prediction"})
    with urllib.request.urlopen(request, timeout=120) as response, open(target, mode) as out:
        shutil.copyfileobj(response, out, length=1 << 20)


def _download_archive(name: str, archive: Path, archive_hash: str) -> None:
    """Try the official bucket first, then the split-file mirror on GitHub."""
    try:
        print(f"  downloading {name}.tar.gz from the official bucket ...", flush=True)
        _fetch(PRIMARY_URL.format(name=name), archive)
        if sha256(archive) == archive_hash:
            return
        print("  official bucket returned an incomplete file; trying the GitHub mirror ...", flush=True)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as error:
        print(f"  official bucket failed ({error}); trying the GitHub mirror ...", flush=True)

    archive.unlink(missing_ok=True)
    for file in MIRROR_FILES[name]:  # append the parts in order
        _fetch(MIRROR_URL.format(file=file), archive, mode="ab")


def ensure_table(name: str, data_dir: Path) -> Path:
    """Make sure ``<data_dir>/<name>.csv`` exists and matches the published checksum."""
    archive_hash, csv_hash = TABLES[name]
    csv_path = data_dir / f"{name}.csv"
    if csv_path.exists():
        if sha256(csv_path) == csv_hash:
            print(f"{name}.csv already present, checksum OK")
            return csv_path
        print(f"{name}.csv exists but its checksum is wrong; downloading again")
        csv_path.unlink()

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{name}.tar.gz"
    if not (archive.exists() and sha256(archive) == archive_hash):
        _download_archive(name, archive, archive_hash)
    if sha256(archive) != archive_hash:
        raise RuntimeError(f"Checksum mismatch for {archive} after trying both sources. Run the script again.")

    # Extract only the expected member, never trusting paths stored in the archive.
    with tarfile.open(archive, "r:gz") as tar:
        member = next((m for m in tar.getmembers() if Path(m.name).name == f"{name}.csv" and m.isfile()), None)
        if member is None:
            raise RuntimeError(f"{name}.csv not found inside {archive}")
        source = tar.extractfile(member)
        with open(csv_path, "wb") as out:
            shutil.copyfileobj(source, out, length=1 << 20)
    if sha256(csv_path) != csv_hash:
        raise RuntimeError(f"Checksum mismatch for {csv_path} after extraction.")
    archive.unlink()
    print(f"{name}.csv ready ({csv_path.stat().st_size / 1e6:.0f} MB), checksum OK")
    return csv_path


def ensure_data(data_dir: str | Path = "data/raw") -> Path:
    """Download and verify all tables. Safe to call repeatedly."""
    data_dir = Path(data_dir)
    for name in TABLES:
        ensure_table(name, data_dir)
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", default="data/raw", help="target folder (default: data/raw)")
    args = parser.parse_args()
    try:
        ensure_data(args.data_dir)
    except Exception as error:  # noqa: BLE001 - show a readable message and a non-zero exit code
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
