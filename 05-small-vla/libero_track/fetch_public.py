"""Fetch the small pinned public sample and official simulator without fetching all LIBERO demos."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parent / "assets"
REVISION = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
SIM_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
DATA = f"https://huggingface.co/datasets/HuggingFaceVLA/libero/resolve/{REVISION}/"
OFFICIAL_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
OFFICIAL = f"https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/resolve/{OFFICIAL_REVISION}/"
TASK_FILE = "libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5"
TASK_SHA = "20252c7cf98cd7437061f7f200ae7b6cb6219fabbd53b4536dfaa8abda6ab737"
SHARDS = ("data/chunk-000/file-000.parquet", "meta/episodes/chunk-000/file-000.parquet",
          "meta/tasks.parquet", "meta/info.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_file(name, size, digest=None, git_blob=None, base_url=DATA, target_root=ROOT):
    path = target_root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    def valid(p):
        if not p.is_file() or p.stat().st_size != size:
            return False
        if digest:
            return sha(p) == digest
        blob = f"blob {size}".encode() + bytes([0]) + p.read_bytes()
        return hashlib.sha1(blob).hexdigest() == git_blob
    if valid(path):
        return
    unit = 12 * 1024 ** 2
    def part(start):
        end = min(size, start + unit) - 1
        request = urllib.request.Request(base_url + name + f"?part={start}",
                                         headers={"Range": f"bytes={start}-{end}"} if size > unit else {})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=40) as response:
                    if size > unit and response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("The server did not return the requested byte interval")
                    content = response.read()
                if len(content) != end - start + 1:
                    raise ValueError("Truncated response")
                return content
            except (ValueError, OSError):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    partial = path.with_suffix(".verified-partial")
    with ThreadPoolExecutor(max_workers=3) as pool, partial.open("wb") as stream:
        for content in pool.map(part, range(0, size, unit)):
            stream.write(content)
    if not valid(partial):
        raise ValueError(f"Digest mismatch for {name}")
    partial.replace(path)
    print(name, size, flush=True)


def fetch(sim, lerobot, tasks):
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT.parent / "goal_manifest.json").read_text(encoding="utf-8"))
    if manifest["data_revision"] != OFFICIAL_REVISION:
        raise RuntimeError("Task manifest and downloader use different revisions")
    selected = list(manifest["tasks"]) if tasks == ["all"] else tasks
    for task in selected:
        data_file = manifest["tasks"][task]
        fetch_file(data_file["file"], data_file["size"], digest=data_file["sha256"], base_url=OFFICIAL)
    if lerobot:
        index = ROOT / "metadata.json"
        if not index.exists():
            url = f"https://huggingface.co/api/datasets/HuggingFaceVLA/libero/revision/{REVISION}?blobs=true"
            with urllib.request.urlopen(url, timeout=30) as response:
                index.write_bytes(response.read())
        info = json.loads(index.read_bytes())
        if info["sha"] != REVISION:
            raise ValueError("Dataset revision mismatch")
        files = {x["rfilename"]: x for x in info["siblings"]}
        for name in SHARDS:
            row = files[name]
            fetch_file(name, row["size"], row.get("lfs", {}).get("sha256"), row.get("blobId"))
    if sim:
        source = ROOT / "source"
        source.mkdir(exist_ok=True)
        zip_path = source / "libero.zip"
        official_sha = "53b6776952c61959f75ac9a9e413f0cd383ab7a9b98f24a899e50b61ec315fb6"
        if not zip_path.exists() or sha(zip_path) != official_sha:
            url = f"https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/zip/{SIM_REVISION}"
            partial = zip_path.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            if sha(partial) != official_sha:
                raise ValueError("Unexpected simulator archive bytes")
            partial.replace(zip_path)
        with zipfile.ZipFile(zip_path) as repo:
            repo.extractall(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--inspect-lerobot", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=["open_the_middle_drawer_of_the_cabinet"])
    args = parser.parse_args()
    fetch(args.sim, args.inspect_lerobot, args.tasks)
