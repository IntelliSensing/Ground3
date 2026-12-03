#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

# Data root: ../datasets next to the repository (override with GROUND3_DATA_ROOT).
DATA_ROOT = os.environ.get(
    "GROUND3_DATA_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "datasets")))


IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
SOURCE_CHOICES = ["OpenEarthMap-SAR", "SpaceNet9", "SpaceNet6", "M4-SAR"]
OPT_DIR_NAMES = {
    "opt",
    "opts",
    "rgb",
    "rgbs",
    "image",
    "images",
    "optical",
    "optical_images",
    "rgb_images",
    "eo_images",
}
SAR_DIR_NAMES = {"sar", "sars", "sar_images"}
LABEL_DIR_NAMES = {"label", "labels", "mask", "masks"}


try:
    AFFINE_TRANSFORM = Image.Transform.AFFINE
    BILINEAR_RESAMPLE = Image.Resampling.BILINEAR
except AttributeError:  # Pillow < 9 fallback.
    AFFINE_TRANSFORM = Image.AFFINE
    BILINEAR_RESAMPLE = Image.BILINEAR


def iter_images(directory):
    if directory is None or not directory.is_dir():
        return {}
    return {
        path.stem: path.resolve()
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def find_named_child(split_dir, names):
    if not split_dir.is_dir():
        return None
    for child in sorted(split_dir.iterdir()):
        if child.is_dir() and child.name.lower() in names:
            return child
    return None


def collect_openearthmap(root, splits):
    samples = []
    split_counts = {}
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            split_counts[split] = 0
            continue

        opt_dir = find_named_child(split_dir, OPT_DIR_NAMES)
        sar_dir = find_named_child(split_dir, SAR_DIR_NAMES)
        label_dir = find_named_child(split_dir, LABEL_DIR_NAMES)
        if opt_dir is None or sar_dir is None:
            split_counts[split] = 0
            continue

        opt_images = iter_images(opt_dir)
        sar_images = iter_images(sar_dir)
        label_images = iter_images(label_dir) if label_dir is not None else {}

        split_samples = []
        for stem in sorted(set(opt_images) & set(sar_images)):
            item = {
                "source": "OpenEarthMap-SAR",
                "split": split,
                "id": f"OpenEarthMap-SAR_{split}_{stem}",
                "opt_path": str(opt_images[stem]),
                "sar_path": str(sar_images[stem]),
            }
            if stem in label_images:
                item["label_path"] = str(label_images[stem])
            split_samples.append(item)
        split_counts[split] = len(split_samples)
        samples.extend(split_samples)
    return samples, split_counts


def find_first_dir(root, name):
    if not root.is_dir():
        return None
    for path in sorted(root.rglob(name)):
        if path.is_dir() and path.name == name:
            return path
    return None


def spacenet6_key(path):
    stem = path.stem
    match = re.search(r"tile[_-]?\d+", stem, flags=re.IGNORECASE)
    if match:
        return match.group(0).lower().replace("-", "_")

    key = stem
    for token in ("SAR-Intensity", "SAR_Intensity", "PS-RGB", "PS_RGB", "PS-RGBNIR", "PS-MS", "PAN", "MS"):
        key = key.replace(token, "")
    key = re.sub(r"[_-]+", "_", key).strip("_").lower()
    return key


def collect_spacenet6(root):
    ps_rgb_dir = find_first_dir(root, "PS-RGB")
    sar_dir = find_first_dir(root, "SAR-Intensity")
    if ps_rgb_dir is None or sar_dir is None:
        return [], {"missing_dirs": True, "ps_rgb_dir": str(ps_rgb_dir), "sar_dir": str(sar_dir)}

    opt_images = {
        spacenet6_key(path): path.resolve()
        for path in sorted(ps_rgb_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    sar_images = {
        spacenet6_key(path): path.resolve()
        for path in sorted(sar_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }

    samples = []
    for key in sorted(set(opt_images) & set(sar_images)):
        samples.append(
            {
                "source": "SpaceNet6",
                "split": "train",
                "id": f"SpaceNet6_{key}",
                "opt_path": str(opt_images[key]),
                "sar_path": str(sar_images[key]),
            }
        )
    stats = {
        "ps_rgb_dir": str(ps_rgb_dir),
        "sar_dir": str(sar_dir),
        "opt_images": len(opt_images),
        "sar_images": len(sar_images),
        "pairs": len(samples),
    }
    return samples, stats


def resolve_m4sar_dataset_root(root):
    root = root.expanduser()
    if (root / "optical" / "images").is_dir() and (root / "sar" / "images").is_dir():
        return root
    nested = root / "M4-SAR"
    if (nested / "optical" / "images").is_dir() and (nested / "sar" / "images").is_dir():
        return nested
    return root


def _m4sar_sort_key(stem):
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def collect_m4sar(root, splits):
    dataset_root = resolve_m4sar_dataset_root(root)
    samples = []
    split_counts = {}
    for split in splits:
        opt_dir = dataset_root / "optical" / "images" / split
        sar_dir = dataset_root / "sar" / "images" / split
        opt_label_dir = dataset_root / "optical" / "labels" / split
        sar_label_dir = dataset_root / "sar" / "labels" / split
        if not opt_dir.is_dir() or not sar_dir.is_dir():
            split_counts[split] = 0
            continue

        opt_images = iter_images(opt_dir)
        sar_images = iter_images(sar_dir)
        opt_labels = {
            path.stem: path.resolve()
            for path in sorted(opt_label_dir.glob("*.txt"))
            if path.is_file()
        } if opt_label_dir.is_dir() else {}
        sar_labels = {
            path.stem: path.resolve()
            for path in sorted(sar_label_dir.glob("*.txt"))
            if path.is_file()
        } if sar_label_dir.is_dir() else {}

        split_samples = []
        for stem in sorted(set(opt_images) & set(sar_images), key=_m4sar_sort_key):
            item = {
                "source": "M4-SAR",
                "split": split,
                "id": f"M4-SAR_{split}_{stem}",
                "opt_path": str(opt_images[stem]),
                "sar_path": str(sar_images[stem]),
            }
            if stem in opt_labels:
                item["opt_label_path"] = str(opt_labels[stem])
            if stem in sar_labels:
                item["sar_label_path"] = str(sar_labels[stem])
            split_samples.append(item)
        split_counts[split] = len(split_samples)
        samples.extend(split_samples)

    stats = {"dataset_root": str(dataset_root), "splits": split_counts}
    return samples, stats


def read_tiepoints(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                (
                    float(row["optical_col"]),
                    float(row["optical_row"]),
                    float(row["sar_col"]),
                    float(row["sar_row"]),
                )
            )
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, :2], arr[:, 2:]


def fit_affine(opt_xy, sar_xy):
    design = np.c_[opt_xy, np.ones(len(opt_xy), dtype=np.float64)]
    coeff_x = np.linalg.lstsq(design, sar_xy[:, 0], rcond=None)[0]
    coeff_y = np.linalg.lstsq(design, sar_xy[:, 1], rcond=None)[0]
    pred = np.c_[design @ coeff_x, design @ coeff_y]
    residual = np.linalg.norm(pred - sar_xy, axis=1)
    rmse = float(math.sqrt(np.mean(residual**2)))
    return np.r_[coeff_x, coeff_y], rmse


def grid_positions(length, patch_size, stride):
    if length < patch_size:
        return []
    last = length - patch_size
    positions = list(range(0, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


def affine_corners(affine, left, top, patch_size):
    a, b, c, d, e, f = affine
    corners = np.array(
        [
            [left, top],
            [left + patch_size - 1, top],
            [left, top + patch_size - 1],
            [left + patch_size - 1, top + patch_size - 1],
        ],
        dtype=np.float64,
    )
    x = a * corners[:, 0] + b * corners[:, 1] + c
    y = d * corners[:, 0] + e * corners[:, 1] + f
    return np.c_[x, y]


def inside_image(corners, width, height, margin):
    return (
        corners[:, 0].min() >= margin
        and corners[:, 1].min() >= margin
        and corners[:, 0].max() < width - margin
        and corners[:, 1].max() < height - margin
    )


def local_affine(opt_points, sar_points, center_xy, local_k):
    dist = np.linalg.norm(opt_points - center_xy[None, :], axis=1)
    order = np.argsort(dist)
    selected = order[: min(local_k, len(order))]
    affine, rmse = fit_affine(opt_points[selected], sar_points[selected])
    return affine, rmse, float(dist[selected[0]])


def spacenet9_pair_paths(root, scene_prefix, scene_split):
    optical = root / f"{scene_prefix}_optical_{scene_split}.tif"
    sar = root / f"{scene_prefix}_sar_{scene_split}.tif"
    tiepoints = root / f"{scene_prefix}_tiepoints_{scene_split}.csv"
    return optical, sar, tiepoints


def discover_spacenet9_scenes(root):
    scenes = []
    if not root.is_dir():
        return scenes
    for csv_path in sorted(root.glob("*_tiepoints_*.csv")):
        parts = csv_path.stem.split("_tiepoints_")
        if len(parts) != 2:
            continue
        optical, sar, _ = spacenet9_pair_paths(root, parts[0], parts[1])
        if optical.is_file() and sar.is_file():
            scenes.append((parts[0], parts[1]))
    return scenes


def build_spacenet9_scene(
    scene,
    root,
    output_root,
    patch_size,
    stride,
    local_k,
    margin,
    max_rmse,
    max_patches_per_scene,
):
    optical_path, sar_path, tiepoints_path = spacenet9_pair_paths(root, scene[0], scene[1])
    scene_id = f"{scene[0]}_{scene[1]}"
    opt_points, sar_points = read_tiepoints(tiepoints_path)

    opt_dir = output_root / "opt"
    sar_dir = output_root / "sar"
    opt_dir.mkdir(parents=True, exist_ok=True)
    sar_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    skipped_oob = 0
    skipped_rmse = 0

    with Image.open(optical_path) as opt_img, Image.open(sar_path) as sar_img:
        opt_img = opt_img.convert("RGB")
        sar_img = sar_img.convert("L")
        x_positions = grid_positions(opt_img.width, patch_size, stride)
        y_positions = grid_positions(opt_img.height, patch_size, stride)

        for top in y_positions:
            for left in x_positions:
                center = np.array([left + patch_size / 2.0, top + patch_size / 2.0])
                affine, rmse, nearest_dist = local_affine(opt_points, sar_points, center, local_k)
                if max_rmse is not None and rmse > max_rmse:
                    skipped_rmse += 1
                    continue

                corners = affine_corners(affine, left, top, patch_size)
                if not inside_image(corners, sar_img.width, sar_img.height, margin):
                    skipped_oob += 1
                    continue

                a, b, c, d, e, f = affine
                transform = (
                    a,
                    b,
                    a * left + b * top + c,
                    d,
                    e,
                    d * left + e * top + f,
                )
                sample_id = f"SpaceNet9_{scene_id}_x{left:05d}_y{top:05d}"
                opt_out = opt_dir / f"{sample_id}_OPT.png"
                sar_out = sar_dir / f"{sample_id}_SAR.png"

                if not opt_out.is_file():
                    opt_img.crop((left, top, left + patch_size, top + patch_size)).save(opt_out)
                if not sar_out.is_file():
                    sar_img.transform(
                        (patch_size, patch_size),
                        AFFINE_TRANSFORM,
                        transform,
                        resample=BILINEAR_RESAMPLE,
                    ).save(sar_out)

                samples.append(
                    {
                        "source": "SpaceNet9",
                        "split": "train",
                        "id": sample_id,
                        "scene": scene_id,
                        "opt_path": str(opt_out.resolve()),
                        "sar_path": str(sar_out.resolve()),
                        "patch_size": patch_size,
                        "stride": stride,
                        "fit_rmse": round(rmse, 4),
                        "nearest_tiepoint_dist": round(nearest_dist, 4),
                        "source_opt_path": str(optical_path.resolve()),
                        "source_sar_path": str(sar_path.resolve()),
                        "source_tiepoints_path": str(tiepoints_path.resolve()),
                    }
                )
                if max_patches_per_scene is not None and len(samples) >= max_patches_per_scene:
                    return samples, skipped_oob, skipped_rmse

    return samples, skipped_oob, skipped_rmse


def collect_spacenet9(
    root,
    output_root,
    patch_size,
    stride,
    local_k,
    margin,
    max_rmse,
    max_patches_per_scene,
):
    scenes = discover_spacenet9_scenes(root)
    if not scenes:
        return [], {"missing_scenes": True, "root": str(root)}

    all_samples = []
    stats = {"scenes": {}, "skipped_oob": 0, "skipped_rmse": 0}
    for scene in scenes:
        scene_samples, skipped_oob, skipped_rmse = build_spacenet9_scene(
            scene,
            root,
            output_root,
            patch_size,
            stride,
            local_k,
            margin,
            max_rmse,
            max_patches_per_scene,
        )
        scene_id = f"{scene[0]}_{scene[1]}"
        stats["scenes"][scene_id] = {
            "pairs": len(scene_samples),
            "skipped_oob": skipped_oob,
            "skipped_rmse": skipped_rmse,
        }
        stats["skipped_oob"] += skipped_oob
        stats["skipped_rmse"] += skipped_rmse
        all_samples.extend(scene_samples)
    return all_samples, stats


def load_existing_manifest(path):
    if not path.is_file():
        return []
    with open(path) as f:
        raw = json.load(f)
    samples = raw.get("samples", raw) if isinstance(raw, dict) else raw
    if not isinstance(samples, list):
        raise ValueError(f"Unsupported manifest format: {path}")
    return samples


def dedupe(samples):
    seen = set()
    deduped = []
    for item in samples:
        key = item.get("id") or (item.get("opt_path"), item.get("sar_path"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def verify_paths(samples, first_n=5):
    missing = []
    for item in samples:
        for key in ("opt_path", "sar_path", "label_path", "opt_label_path", "sar_label_path"):
            path = item.get(key)
            if path and not Path(path).is_file():
                missing.append((item.get("id"), key, path))
                if len(missing) >= first_n:
                    return missing
    return missing


def parse_args():
    parser = argparse.ArgumentParser(description="Build the unified OPT-SAR paired-image manifest.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=SOURCE_CHOICES,
        choices=SOURCE_CHOICES,
        help="Sources to include in the output manifest.",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(DATA_ROOT, "Ground3", "OPT-SAR-pairs", "OPT-SAR-pairs.json"),
        help="Output JSON manifest path.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing manifest entries whose source is not being rebuilt.",
    )

    parser.add_argument(
        "--openearth-root",
        default=os.path.join(DATA_ROOT, "optsar", "OpenEarthMap-SAR"),
        help="OpenEarthMap-SAR root directory.",
    )
    parser.add_argument("--openearth-splits", nargs="+", default=["train", "val", "test"])

    parser.add_argument(
        "--spacenet9-root",
        default=os.path.join(DATA_ROOT, "optsar", "SpaceNet9", "train"),
        help="Extracted SpaceNet9 train directory.",
    )
    parser.add_argument(
        "--spacenet9-output-root",
        default=os.path.join(DATA_ROOT, "optsar", "SpaceNet9", "pairs_1024", "train"),
        help="Output directory for generated SpaceNet9 patch pairs.",
    )
    parser.add_argument("--spacenet9-patch-size", type=int, default=1024)
    parser.add_argument("--spacenet9-stride", type=int, default=512)
    parser.add_argument("--spacenet9-local-k", type=int, default=24)
    parser.add_argument("--spacenet9-margin", type=int, default=2)
    parser.add_argument("--spacenet9-max-rmse", type=float, default=None)
    parser.add_argument("--spacenet9-max-patches-per-scene", type=int, default=None)

    parser.add_argument(
        "--spacenet6-root",
        default=os.path.join(DATA_ROOT, "optsar", "SpaceNet6"),
        help="SpaceNet6 root directory containing train/AOI_11_Rotterdam/PS-RGB and SAR-Intensity.",
    )
    parser.add_argument(
        "--m4sar-root",
        default=os.path.join(DATA_ROOT, "optsar", "M4-SAR"),
        help="M4-SAR root. It may point to either M4-SAR or the nested M4-SAR/M4-SAR directory.",
    )
    parser.add_argument(
        "--m4sar-splits",
        nargs="+",
        default=["train"],
        help="M4-SAR splits to include. Use 'train val test' if you want all 112K pairs.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output).expanduser()
    selected_sources = set(args.sources)

    samples = []
    if args.append:
        for item in load_existing_manifest(output):
            if item.get("source") not in selected_sources:
                samples.append(item)

    if "OpenEarthMap-SAR" in selected_sources:
        source_samples, stats = collect_openearthmap(Path(args.openearth_root).expanduser(), args.openearth_splits)
        samples.extend(source_samples)
        print(f"OpenEarthMap-SAR: {len(source_samples)} pairs {stats}")

    if "SpaceNet9" in selected_sources:
        source_samples, stats = collect_spacenet9(
            root=Path(args.spacenet9_root).expanduser(),
            output_root=Path(args.spacenet9_output_root).expanduser(),
            patch_size=args.spacenet9_patch_size,
            stride=args.spacenet9_stride,
            local_k=args.spacenet9_local_k,
            margin=args.spacenet9_margin,
            max_rmse=args.spacenet9_max_rmse,
            max_patches_per_scene=args.spacenet9_max_patches_per_scene,
        )
        samples.extend(source_samples)
        print(f"SpaceNet9: {len(source_samples)} pairs {stats}")

    if "SpaceNet6" in selected_sources:
        source_samples, stats = collect_spacenet6(Path(args.spacenet6_root).expanduser())
        samples.extend(source_samples)
        print(f"SpaceNet6: {len(source_samples)} pairs {stats}")

    if "M4-SAR" in selected_sources:
        source_samples, stats = collect_m4sar(Path(args.m4sar_root).expanduser(), args.m4sar_splits)
        samples.extend(source_samples)
        print(f"M4-SAR: {len(source_samples)} pairs {stats}")

    samples = dedupe(samples)
    missing = verify_paths(samples)
    if missing:
        raise RuntimeError(f"Missing paths in manifest, first entries: {missing}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(samples, f, indent=2)

    counts = {}
    for item in samples:
        counts[item.get("source", "unknown")] = counts.get(item.get("source", "unknown"), 0) + 1
    print(f"Wrote {len(samples)} pairs to {output}")
    print(f"Source counts: {counts}")


if __name__ == "__main__":
    main()
