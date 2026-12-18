"""
Dataset Preparation, Source-Image Grouping & Leak-Free Splitting Script for PlantCare
Handles:
1. Loading verified real images from ml/dataset/raw/ and source_manifest.json
2. Exact SHA-256 deduplication and perceptual-hash (dHash) near-duplicate grouping
3. Source-image grouped stratified Train / Val / Test splitting (70% / 15% / 15%)
   so related images (same physical leaf or near-identical variants) never cross splits
4. Cross-split leakage verification and dataset metadata generation
"""

import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"
MANIFEST_PATH = DATASET_DIR / "source_manifest.json"

SUPPORTED_CLASSES = [
    "apple_black_rot",
    "apple_cedar_apple_rust",
    "apple_healthy",
    "apple_scab",
    "corn_common_rust",
    "corn_healthy",
    "corn_northern_leaf_blight",
    "grape_black_rot",
    "grape_esca_black_measles",
    "grape_healthy",
    "pepper_bell_bacterial_spot",
    "pepper_bell_healthy",
    "potato_early_blight",
    "potato_healthy",
    "potato_late_blight",
    "tomato_bacterial_spot",
    "tomato_early_blight",
    "tomato_healthy",
    "tomato_late_blight",
    "tomato_septoria_leaf_spot",
    "tomato_yellow_leaf_curl_virus",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Computes 64-bit difference hash (dHash) for perceptual similarity."""
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.array(resized)
    difference = pixels[:, 1:] > pixels[:, :-1]
    decimal_val = 0
    for idx, val in enumerate(difference.flatten()):
        if val:
            decimal_val |= (1 << idx)
    return decimal_val


def hamming_distance(hash1: int, hash2: int) -> int:
    """Calculates bit difference between two 64-bit perceptual hashes."""
    return (hash1 ^ hash2).bit_count()


def compute_orientation_dhashes(image: Image.Image) -> List[int]:
    """Computes dHashes across original, horizontal flip, and 90/180/270 rotations."""
    rgb = image.convert("RGB")
    return [
        compute_dhash(rgb),
        compute_dhash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        compute_dhash(rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM)),
        compute_dhash(rgb.rotate(90)),
        compute_dhash(rgb.rotate(180)),
        compute_dhash(rgb.rotate(270)),
    ]


def load_source_groups() -> Dict[Tuple[str, str], Dict]:
    """Loads source_manifest.json if present for explicit source-leaf grouping and attribution."""
    if not MANIFEST_PATH.exists():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {(item["class"], item["filename"]): item for item in data.get("images", [])}


def build_class_source_groups(
    class_name: str,
    image_paths: List[Path],
    manifest_map: Dict[Tuple[str, str], Dict],
    dhash_group_threshold: int = 10,
) -> Tuple[List[List[Path]], int]:
    """
    Deduplicates exact SHA-256 copies and clusters related images into source groups
    using explicit source_group IDs plus orientation-invariant dHash proximity.
    """
    seen_sha = set()
    unique_paths: List[Path] = []
    exact_dups_removed = 0

    for p in image_paths:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if sha in seen_sha:
            exact_dups_removed += 1
            continue
        seen_sha.add(sha)
        unique_paths.append(p)

    n = len(unique_paths)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    gid_first: Dict[str, int] = {}
    base_hashes: List[int] = []
    orient_hashes: List[List[int]] = []

    for idx, p in enumerate(unique_paths):
        meta = manifest_map.get((class_name, p.name), {})
        gid = meta.get("source_group", f"{class_name}_{p.name}")
        if gid in gid_first:
            union(idx, gid_first[gid])
        else:
            gid_first[gid] = idx

        with Image.open(p) as im:
            oh = compute_orientation_dhashes(im)
            base_hashes.append(oh[0])
            orient_hashes.append(oh)

    for i in range(n):
        hi = base_hashes[i]
        for j in range(i + 1, n):
            min_d = min(hamming_distance(hi, hj) for hj in orient_hashes[j])
            if min_d <= dhash_group_threshold:
                union(i, j)

    groups_dict: Dict[int, List[Path]] = defaultdict(list)
    for idx, p in enumerate(unique_paths):
        groups_dict[find(idx)].append(p)

    return list(groups_dict.values()), exact_dups_removed


def split_groups_stratified(
    groups: List[List[Path]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[Path], List[Path], List[Path]]:
    """
    Assigns entire source groups to train / val / test targeting 70/15/15 image ratios,
    guaranteeing at least 1 group in val and test and zero cross-split group overlap.
    """
    shuffled = groups[:]
    random.shuffle(shuffled)
    # Sort slightly by size descending after shuffling? Keep random order for unbiased split
    total_imgs = sum(len(g) for g in shuffled)
    target_val = max(1, round(total_imgs * val_ratio))
    target_test = max(1, round(total_imgs * (1.0 - train_ratio - val_ratio)))

    val_imgs: List[Path] = []
    test_imgs: List[Path] = []
    train_imgs: List[Path] = []

    for idx, grp in enumerate(shuffled):
        remaining_groups = len(shuffled) - idx
        if len(test_imgs) < target_test and remaining_groups > 2:
            test_imgs.extend(grp)
        elif len(val_imgs) < target_val and remaining_groups > 1:
            val_imgs.extend(grp)
        else:
            train_imgs.extend(grp)

    return train_imgs, val_imgs, test_imgs


def prepare_dataset():
    """Rebuilds ml/dataset/processed/{train,val,test} from verified raw images using source grouping."""
    print(f"Preparing source-grouped dataset across {len(SUPPORTED_CLASSES)} classes...")
    manifest_map = load_source_groups()

    for split in ["train", "val", "test"]:
        split_dir = PROCESSED_DIR / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    split_stats = {"train": {}, "val": {}, "test": {}}
    group_stats = {}
    total_exact_dups = 0

    split_shas = {"train": set(), "val": set(), "test": set()}
    split_dhashes = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}

    for class_name in SUPPORTED_CLASSES:
        src_dir = RAW_DIR / class_name
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing raw class directory: {src_dir}")

        images = sorted([p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        if not images:
            raise RuntimeError(f"No images found in {src_dir}")

        groups, exact_dups = build_class_source_groups(class_name, images, manifest_map)
        total_exact_dups += exact_dups

        train_imgs, val_imgs, test_imgs = split_groups_stratified(groups)
        group_stats[class_name] = {
            "total_images": sum(len(g) for g in groups),
            "source_groups": len(groups),
        }

        for split, split_list in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
            target_class_dir = PROCESSED_DIR / split / class_name
            target_class_dir.mkdir(parents=True, exist_ok=True)
            for img_path in split_list:
                shutil.copy2(img_path, target_class_dir / img_path.name)
                split_shas[split].add(hashlib.sha256(img_path.read_bytes()).hexdigest())
                with Image.open(img_path) as im:
                    split_dhashes[split][class_name].append(compute_dhash(im))
            split_stats[split][class_name] = len(split_list)

    # Verify 0% cross-split leakage (exact SHA-256 and within-class dHash <= 6)
    sha_leak_tr_te = len(split_shas["train"] & split_shas["test"])
    sha_leak_va_te = len(split_shas["val"] & split_shas["test"])
    sha_leak_tr_va = len(split_shas["train"] & split_shas["val"])

    dhash_near_tr_te = 0
    dhash_near_va_te = 0
    for c in SUPPORTED_CLASSES:
        for h_te in split_dhashes["test"][c]:
            if any(hamming_distance(h_te, h_tr) <= 10 for h_tr in split_dhashes["train"][c]):
                dhash_near_tr_te += 1
            if any(hamming_distance(h_te, h_va) <= 10 for h_va in split_dhashes["val"][c]):
                dhash_near_va_te += 1

    n_train = sum(split_stats["train"].values())
    n_val = sum(split_stats["val"].values())
    n_test = sum(split_stats["test"].values())

    print("\nSource-Grouped Dataset Split Summary (70% / 15% / 15%):")
    print(f"  Total raw real images: {n_train + n_val + n_test} (exact dups skipped: {total_exact_dups})")
    print(f"  Train samples: {n_train}")
    print(f"  Val samples:   {n_val}")
    print(f"  Test samples:  {n_test}")
    print(f"  SHA-256 cross-split overlap (tr-te / va-te / tr-va): {sha_leak_tr_te} / {sha_leak_va_te} / {sha_leak_tr_va}")
    print(f"  Same-class dHash<=10 leakage (tr-te / va-te): {dhash_near_tr_te} / {dhash_near_va_te}")

    source_summary = {}
    if MANIFEST_PATH.exists():
        source_summary = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")).get("by_source", {})

    metadata = {
        "dataset_name": "PlantCare Real Multi-Source (PlantDoc + DigiGreen + PlantVillage + AppleLeaf9 + AgML)",
        "dataset_version": "3.2",
        "classes": SUPPORTED_CLASSES,
        "num_classes": len(SUPPORTED_CLASSES),
        "total_images": n_train + n_val + n_test,
        "split_counts": {"train": n_train, "val": n_val, "test": n_test},
        "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15},
        "grouping_method": "Source ID (PlantVillage Leaf # / Corn shot # / PlantDoc normalized stem) + orientation-invariant dHash <= 10 connected components",
        "source_counts": source_summary,
        "leakage_checks": {
            "exact_sha256_train_test": sha_leak_tr_te,
            "exact_sha256_val_test": sha_leak_va_te,
            "exact_sha256_train_val": sha_leak_tr_va,
            "within_class_dhash_le10_train_test": dhash_near_tr_te,
            "within_class_dhash_le10_val_test": dhash_near_va_te,
        },
        "group_stats": group_stats,
        "stats": split_stats,
    }
    with open(DATASET_DIR / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    prepare_dataset()
