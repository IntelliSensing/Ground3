"""Download Ground3 data from ModelScope (same content as the HuggingFace repos).

    python tools/download_from_ms.py            # everything: 160k + optsar + bench
    python tools/download_from_ms.py 160k       # Ground3-160K (Stage 1 and 3)
    python tools/download_from_ms.py optsar     # OPT-SAR pairs: manifest + images (Stage 2)
    python tools/download_from_ms.py train      # 160k + optsar
    python tools/download_from_ms.py bench      # Ground3-Bench
    python tools/download_from_ms.py reset      # forget download progress

By default everything goes to ``../datasets`` next to this repository (the path
the training / evaluation scripts read from); use ``--root`` to change it:

    ../datasets/
    ├── DIOR/ DOTA/ LEVIR/ NWPU-VHR-10/ SARDet_100K/ SODA_A/   # images (zips are extracted here)
    ├── optsar/{M4-SAR,OpenEarthMap-SAR,SpaceNet6,SpaceNet9}/   # OPT-SAR images used in Stage 2
    └── Ground3/
        ├── Ground3-160K/Ground3-160K.json, Ground3-160K-cocogt.json
        ├── Ground3-Bench/Ground3-Bench.json, Ground3-Bench-cocogt.json
        └── OPT-SAR-pairs/OPT-SAR-pairs.json

Image paths inside the JSON files are rewritten to absolute paths under the
root after download. Downloads are resumable: finished items are recorded in
``<root>/.ground3_download_progress_ms.json`` and skipped on the next run.
"""

import argparse
import json
import os
import shutil
import zipfile

from modelscope.hub.snapshot_download import snapshot_download
from tqdm import tqdm

TRAIN_REPO = "benqing/Ground3-160K"
BENCH_REPO = "benqing/Ground3-Bench"

DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets"))

# Prefix of the image paths stored in Ground3-160K / Ground3-Bench JSON files.
REMOTE_ROOT = "/home/yrq/data/datasets"

TRAIN_ZIPS = ["DIOR", "DOTA", "NWPU-VHR-10", "LEVIR", "SODA_A", "SARDet_100K"]
# Only the OPT/SAR images referenced by the pair manifest, in their original format (~50 GB zipped).
OPTSAR_ZIPS = ["optsar/M4-SAR", "optsar/OpenEarthMap-SAR", "optsar/SpaceNet6", "optsar/SpaceNet9"]
BENCH_ZIPS = ["DIOR-test", "DOTA-test", "SARDet_100K-test"]

# (file in the repo, local path under <root>/Ground3)
TRAIN_JSONS = [
    ("Ground3-160K.json", "Ground3-160K/Ground3-160K.json"),
    ("Ground3-160K-cocogt.json", "Ground3-160K/Ground3-160K-cocogt.json"),
]
PAIR_MANIFEST = ("OPT-SAR-pairs/OPT-SAR-pairs.json", "OPT-SAR-pairs/OPT-SAR-pairs.json")
BENCH_JSONS = [
    ("Ground3-Bench.json", "Ground3-Bench/Ground3-Bench.json"),
    ("Ground3-Bench-cocogt.json", "Ground3-Bench/Ground3-Bench-cocogt.json"),
]


class Progress:
    def __init__(self, root):
        self.path = os.path.join(root, ".ground3_download_progress_ms.json")
        self.done = {}
        if os.path.isfile(self.path):
            with open(self.path, encoding="utf-8") as f:
                self.done = json.load(f)

    def __contains__(self, key):
        return self.done.get(key, False)

    def mark(self, key):
        self.done[key] = True
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.done, f, indent=2)


def fix_image_paths(json_path, root):
    """Replace the original absolute image prefix with the local data root."""
    with open(json_path, encoding="utf-8") as f:
        text = f.read()
    new_text = text.replace(REMOTE_ROOT, root.replace("\\", "/"))
    if new_text != text:
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(new_text)


def fix_manifest_paths(json_path, root):
    """OPT-SAR manifest paths are relative to the data root; make them absolute."""
    with open(json_path, encoding="utf-8") as f:
        pairs = json.load(f)
    for p in pairs:
        for key, value in p.items():
            if key.endswith("_path") and isinstance(value, str) and not os.path.isabs(value):
                p[key] = os.path.join(root, value)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False)


def fetch(repo_id, repo_file, local_dir):
    """Download one file of a ModelScope dataset repo into local_dir and return its path."""
    snapshot_download(repo_id, repo_type="dataset", allow_file_pattern=repo_file, local_dir=local_dir)
    return os.path.join(local_dir, repo_file)


def download_zip(repo_id, name, root):
    """Download datasets/<name>.zip, extract it into the root and delete the zip."""
    tmp_dir = os.path.join(root, ".download_tmp")
    zip_path = fetch(repo_id, f"datasets/{name}.zip", tmp_dir)
    with zipfile.ZipFile(zip_path) as zf:
        for member in tqdm(zf.namelist(), desc=f"  extract {name}.zip", unit="file", leave=False):
            zf.extract(member, root)
    os.remove(zip_path)


def download_json(repo_id, repo_file, local_rel, root, fix):
    tmp_dir = os.path.join(root, ".download_tmp")
    src = fetch(repo_id, repo_file, tmp_dir)
    dst = os.path.join(root, "Ground3", local_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    os.replace(src, dst)
    fix(dst, root)


def run(repo_id, zips, jsons, root, progress, tag):
    tasks = [("zip", z) for z in zips] + [("json", j) for j in jsons]
    failed = 0
    for kind, item in tqdm(tasks, desc=tag, unit="item"):
        key = f"{tag}::{item if kind == 'zip' else item[0]}"
        if key in progress:
            continue
        try:
            if kind == "zip":
                download_zip(repo_id, item, root)
            else:
                repo_file, local_rel = item
                fix = fix_manifest_paths if (repo_file, local_rel) == PAIR_MANIFEST else fix_image_paths
                download_json(repo_id, repo_file, local_rel, root, fix)
            progress.mark(key)
            tqdm.write(f"[done] {key}")
        except Exception as e:  # keep going; rerun to retry the failed items
            tqdm.write(f"[failed] {key}: {e}")
            failed += 1
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", nargs="?", default="all", choices=["all", "train", "160k", "optsar", "bench", "reset"],
                        help="train = 160k + optsar")
    parser.add_argument("--root", default=DEFAULT_ROOT, help=f"data root (default: {DEFAULT_ROOT})")
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    os.makedirs(root, exist_ok=True)
    progress = Progress(root)

    if args.what == "reset":
        if os.path.isfile(progress.path):
            os.remove(progress.path)
        print("download progress reset")
        return
    print(f"data root: {root}")
    failed = 0
    if args.what in ("all", "train", "160k"):
        failed += run(TRAIN_REPO, TRAIN_ZIPS, TRAIN_JSONS, root, progress, "train")
    if args.what in ("all", "train", "optsar"):
        failed += run(TRAIN_REPO, OPTSAR_ZIPS, [PAIR_MANIFEST], root, progress, "optsar")
    if args.what in ("all", "bench"):
        failed += run(BENCH_REPO, BENCH_ZIPS, BENCH_JSONS, root, progress, "bench")
    if failed:
        print(f"{failed} item(s) failed; rerun the same command to retry them")
    else:
        shutil.rmtree(os.path.join(root, ".download_tmp"), ignore_errors=True)
        print("all done")


if __name__ == "__main__":
    main()
