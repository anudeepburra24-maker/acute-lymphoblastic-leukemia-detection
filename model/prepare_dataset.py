"""
Stage 3: Download and prepare the genuine C-NMC 2019 Acute Lymphoblastic Leukemia dataset.
Source: https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019
Citation: Mourya, S., Kant, S., Kumar, P., Gupta, A., & Gupta, R. (2019).
          ALL Challenge dataset of ISBI 2019 (C-NMC 2019).
          DOI: 10.7937/tcia.2019.dc64i46r

Strict patient-level splitting (by subject_id) prevents data leakage between
train, validation, and test sets.
"""

import io
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq
import requests
from PIL import Image

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "raw_shards")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
SUMMARY_PATH = os.path.join(BASE_DIR, "dataset_summary.json")

HF_API_URL = "https://huggingface.co/api/datasets/dwb2023/cnmc-leukemia-2019/tree/main/data"
HF_RAW_BASE = "https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019/resolve/main/"

# Choose 3 representative shards across the 13 shards initially
# Shard 0, 6, 11 give good spread; if either class lacks enough patients we fetch more
INITIAL_SHARDS = [
    "data/train-00000-of-00013.parquet",
    "data/train-00005-of-00013.parquet",
    "data/train-00010-of-00013.parquet",
]
RESIZE_TO = (224, 224)  # Preserve high quality on disk while keeping storage manageable
RANDOM_SEED = 42


def download_shard(rel_path: str, max_retries: int = 5) -> str:
    import time

    os.makedirs(RAW_DIR, exist_ok=True)
    local_name = os.path.basename(rel_path)
    local_path = os.path.join(RAW_DIR, local_name)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 10 * 1024 * 1024:
        print(f"  [Cached] {local_name} ({os.path.getsize(local_path)/1048576:.1f} MB)", flush=True)
        return local_path

    url = HF_RAW_BASE + rel_path
    tmp_path = local_path + ".part"

    for attempt in range(1, max_retries + 1):
        downloaded = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        print(
            f"  [Downloading] {local_name} (attempt {attempt}/{max_retries}, starting at {downloaded/1048576:.1f} MB) ...",
            flush=True,
        )
        try:
            with requests.get(url, stream=True, headers=headers, timeout=(30, 60)) as r:
                if r.status_code == 416:
                    # Already fully downloaded
                    break
                r.raise_for_status()
                mode = "ab" if (downloaded > 0 and r.status_code == 206) else "wb"
                if mode == "wb":
                    downloaded = 0
                next_log = downloaded + 10 * 1024 * 1024
                with open(tmp_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded >= next_log:
                                print(f"    ... {downloaded/1048576:.1f} MB", flush=True)
                                next_log = downloaded + 10 * 1024 * 1024
            os.replace(tmp_path, local_path)
            print(f"  [Done] {local_name} ({downloaded/1048576:.1f} MB)", flush=True)
            return local_path
        except Exception as exc:
            print(f"  [Retryable error] {local_name}: {exc}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(3 * attempt)

    if os.path.exists(tmp_path):
        os.replace(tmp_path, local_path)
    return local_path


def normalize_label(label_val, class_label_val) -> str:
    """Map dataset labels strictly to 'Normal' or 'Leukemia'."""
    raw = str(class_label_val or label_val or "").strip().lower()
    if raw in ("all", "cancer", "leukemia"):
        return "Leukemia"
    if raw in ("hem", "healthy", "normal"):
        return "Normal"
    raise ValueError(f"Unknown label encountered: label={label_val}, class_label={class_label_val}")


def split_patients(subject_classes: dict, seed: int = RANDOM_SEED):
    """
    Stratified patient-level split so each class appears in train, validation, and test
    with ZERO subject_id overlap across splits.
    Target ratio: ~70% train, ~15% validation, ~15% test (by patient).
    """
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for sid, cls_counts in subject_classes.items():
        # Assign patient to its dominant class (C-NMC subjects are strictly single-class)
        dominant_cls = cls_counts.most_common(1)[0][0]
        by_class[dominant_cls].append(sid)

    splits = {"train": set(), "validation": set(), "test": set()}
    for cls, sids in sorted(by_class.items()):
        sids = sorted(sids)
        rng.shuffle(sids)
        n = len(sids)
        if n < 3:
            raise RuntimeError(f"Class '{cls}' has only {n} unique patients; need at least 3 for patient-level split.")
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        n_train = n - n_val - n_test
        if n_train < 1:
            n_train = 1
            n_val = max(1, (n - 1) // 2)
            n_test = n - n_train - n_val

        splits["train"].update(sids[:n_train])
        splits["validation"].update(sids[n_train : n_train + n_val])
        splits["test"].update(sids[n_train + n_val :])

    return splits


def main():
    print("=== Stage 3: C-NMC 2019 Dataset Preparation ===")

    # Ensure clean class folders (Normal / Leukemia)
    # Note: Windows filesystem is case-insensitive, so handle existing folders gracefully.
    for split_name in ("train", "validation", "test"):
        for old_sub in ("all",):
            old_path = os.path.join(DATASET_DIR, split_name, old_sub)
            if os.path.isdir(old_path):
                try:
                    shutil.rmtree(old_path)
                except OSError:
                    pass
        for cls_name in ("Normal", "Leukemia"):
            target = os.path.join(DATASET_DIR, split_name, cls_name)
            os.makedirs(target, exist_ok=True)
            # Clear existing image files from prior runs (ignoring locked directories)
            for fname in os.listdir(target):
                fpath = os.path.join(target, fname)
                if os.path.isfile(fpath):
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass

    # List available shards from HF API
    api_resp = requests.get(HF_API_URL, timeout=30)
    api_resp.raise_for_status()
    all_shards = sorted([x["path"] for x in api_resp.json() if x["path"].endswith(".parquet")])
    print(f"Found {len(all_shards)} parquet shards on Hugging Face.")

    selected_shards = list(INITIAL_SHARDS)
    downloaded_paths = []
    for s in selected_shards:
        downloaded_paths.append(download_shard(s))

    # First pass: inspect metadata across downloaded shards
    def scan_shards(paths):
        subj_cls = defaultdict(Counter)
        fold_counts = Counter()
        total_rows = 0
        for p in paths:
            pf = pq.ParquetFile(p)
            tbl = pf.read(columns=["subject_id", "label", "class_label", "fold"])
            sids = tbl["subject_id"].to_pylist()
            labels = tbl["label"].to_pylist()
            clabels = tbl["class_label"].to_pylist()
            folds = tbl["fold"].to_pylist()
            for sid, lv, clv, fv in zip(sids, labels, clabels, folds):
                cls = normalize_label(lv, clv)
                subj_cls[str(sid)][cls] += 1
                fold_counts[str(fv)] += 1
                total_rows += 1
        return subj_cls, fold_counts, total_rows

    subject_classes, fold_counts, total_rows = scan_shards(downloaded_paths)
    class_patient_counts = Counter(v.most_common(1)[0][0] for v in subject_classes.values())
    print(f"Scanned {total_rows} rows across {len(downloaded_paths)} shards.")
    print(f"Unique patients per class: {dict(class_patient_counts)}")
    print(f"Fold distribution: {dict(fold_counts)}")

    # Ensure both classes have at least 6 unique patients for robust stratified split
    remaining = [s for s in all_shards if s not in selected_shards]
    while (class_patient_counts.get("Normal", 0) < 6 or class_patient_counts.get("Leukemia", 0) < 6) and remaining:
        next_shard = remaining.pop(0)
        print(f"Fetching additional shard for class/patient coverage: {next_shard}")
        selected_shards.append(next_shard)
        downloaded_paths.append(download_shard(next_shard))
        subject_classes, fold_counts, total_rows = scan_shards(downloaded_paths)
        class_patient_counts = Counter(v.most_common(1)[0][0] for v in subject_classes.values())
        print(f"  Updated unique patients per class: {dict(class_patient_counts)}")

    # Check if any patient has mixed labels
    mixed = [sid for sid, c in subject_classes.items() if len(c) > 1]
    if mixed:
        print(f"Warning: {len(mixed)} patients have mixed labels: {mixed[:5]}")

    # Perform strict patient-level split
    patient_splits = split_patients(subject_classes, seed=RANDOM_SEED)

    # Verify ZERO patient leakage
    assert patient_splits["train"].isdisjoint(patient_splits["validation"]), "Leakage: train & val!"
    assert patient_splits["train"].isdisjoint(patient_splits["test"]), "Leakage: train & test!"
    assert patient_splits["validation"].isdisjoint(patient_splits["test"]), "Leakage: val & test!"

    sid_to_split = {}
    for sp, sids in patient_splits.items():
        for sid in sids:
            sid_to_split[sid] = sp

    # Extract & verify every image
    counts = {sp: {"Normal": 0, "Leukemia": 0} for sp in ("train", "validation", "test")}
    corrupted = 0
    seen_names = set()
    duplicates_skipped = 0

    for shard_idx, p in enumerate(downloaded_paths):
        pf = pq.ParquetFile(p)
        print(f"Extracting {os.path.basename(p)} ({pf.num_row_groups} row groups)...")
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(
                rg,
                columns=["subject_id", "image", "label", "class_label", "fold", "original_image_name"],
            )
            for row in tbl.to_pylist():
                orig_name = str(row["original_image_name"])
                if orig_name in seen_names:
                    duplicates_skipped += 1
                    continue
                seen_names.add(orig_name)

                sid = str(row["subject_id"])
                cls = normalize_label(row["label"], row["class_label"])
                sp = sid_to_split[sid]

                img_info = row["image"]
                img_bytes = img_info["bytes"] if isinstance(img_info, dict) else img_info
                if not img_bytes:
                    corrupted += 1
                    continue

                try:
                    with Image.open(io.BytesIO(img_bytes)) as img:
                        img = img.convert("RGB")
                        img = img.resize(RESIZE_TO, Image.Resampling.BILINEAR)
                        stem = os.path.splitext(os.path.basename(orig_name))[0]
                        safe_stem = "".join(c for c in stem if c.isalnum() or c in ("_", "-"))
                        out_name = f"s{shard_idx}_{safe_stem}.jpg"
                        out_path = os.path.join(DATASET_DIR, sp, cls, out_name)
                        img.save(out_path, format="JPEG", quality=92)
                        counts[sp][cls] += 1
                except Exception as exc:
                    corrupted += 1
                    if corrupted <= 5:
                        print(f"  Skipped corrupted image {orig_name}: {exc}")

    summary = {
        "dataset_name": "C-NMC 2019 (ISBI 2019 ALL Challenge)",
        "source_url": "https://huggingface.co/datasets/dwb2023/cnmc-leukemia-2019",
        "citation": "Mourya, S., Kant, S., Kumar, P., Gupta, A., & Gupta, R. (2019). ALL Challenge dataset of ISBI 2019 (C-NMC 2019). The Cancer Imaging Archive.",
        "doi": "10.7937/tcia.2019.dc64i46r",
        "license": "MIT (Hugging Face repository metadata)",
        "shards_used": selected_shards,
        "total_shards_available": len(all_shards),
        "split_methodology": "Stratified patient-level split by subject_id (70% train / 15% validation / 15% test per class). Zero patient overlap verified across all splits.",
        "random_seed": RANDOM_SEED,
        "extracted_image_size": list(RESIZE_TO),
        "image_counts": counts,
        "total_extracted_images": sum(sum(v.values()) for v in counts.values()),
        "corrupted_skipped": corrupted,
        "duplicates_skipped": duplicates_skipped,
        "patient_counts": {sp: len(sids) for sp, sids in patient_splits.items()},
        "patients_by_split": {sp: sorted(sids) for sp, sids in patient_splits.items()},
        "patients_per_class_total": dict(class_patient_counts),
        "fold_distribution_in_shards": dict(fold_counts),
        "patient_leakage_check": "PASSED (0 overlapping subject_ids between train, validation, and test)",
    }

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Extraction Complete ===")
    print(json.dumps({
        "image_counts": counts,
        "total_extracted_images": summary["total_extracted_images"],
        "patient_counts": summary["patient_counts"],
        "patients_per_class_total": summary["patients_per_class_total"],
        "corrupted_skipped": corrupted,
        "duplicates_skipped": duplicates_skipped,
        "patient_leakage_check": summary["patient_leakage_check"],
    }, indent=2))
    print(f"Summary written to: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
