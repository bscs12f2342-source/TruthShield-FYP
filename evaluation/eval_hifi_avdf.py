# -*- coding: utf-8 -*-
"""
eval_hifi_avdf.py
------------------
Evaluation bridge for running HAVIC / TruthShield inference pipeline
on the HiFi-AVDF dataset (JielunPeng/HiFi-AVDF from Hugging Face).
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_hifi_avdf.py
------------------
Evaluation bridge for running HAVIC's sliding-window inference pipeline
on the HiFi-AVDF dataset (JielunPeng/HiFi-AVDF from Hugging Face).

Usage:
    python evaluation/eval_hifi_avdf.py \
        --finetune_path <path_to_finetuned_model.pth> \
        [--streaming] \
        [--split train] \
        [--output_dir results] \
        [--temp_dir evaluation/truthshield_tmp] \
        [--window_size_frames 16] \
        [--window_stride_frames 2] \
        [--max_time 10] \
        [--max_workers 2] \
        [--threshold 0.5] \
        [--verbose]

Outputs:
    - results/baseline_hifi_avdf.json  (full metrics report)
    - results/baseline_hifi_avdf.csv   (per-sample predictions + aggregate metrics)
"""

import argparse
import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Ensure we can import from src/truthshield
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from truthshield.config import (
    HF_DATASET_NAME,
    HF_DATASET_SPLIT,
    REQUIRED_COLUMNS,
    DEFAULT_FINETUNE_PATH,
    OUTPUT_DIR,
    TEMP_DIR,
    METRICS_OUTPUT_JSON,
    METRICS_OUTPUT_CSV,
    BRIDGE_CSV_PATH,
    WINDOW_SIZE_FRAMES,
    WINDOW_STRIDE_FRAMES,
    MAX_TIME,
    MAX_WORKERS,
    THRESHOLD,
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate HAVIC on HiFi-AVDF dataset via sliding-window inference."
    )
    # Required
    parser.add_argument(
        "--finetune_path",
        type=str,
        default=str(DEFAULT_FINETUNE_PATH),
        help="Path to finetuned HAVIC model weights (default: weights/model_to_be_ft.pth)",
    )

    # Dataset options
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=HF_DATASET_NAME,
        help="Hugging Face dataset repo ID",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=HF_DATASET_SPLIT,
        help="Dataset split to evaluate (train/test/validation)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        default=False,
        help="Use streaming mode (no local cache). Default: False (uses local cache).",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Dataset revision (commit/tag)",
    )

    # Output options
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="Directory to save metrics JSON/CSV",
    )
    parser.add_argument(
        "--temp_dir",
        type=str,
        default=str(TEMP_DIR),
        help="Temporary directory for intermediate files (downloaded zips, bridge CSV)",
    )

    # Sliding-window inference hyperparameters (mirror evaluation/sliding_window_infer.py)
    parser.add_argument("--window_size_frames", type=int, default=WINDOW_SIZE_FRAMES)
    parser.add_argument("--window_stride_frames", type=int, default=WINDOW_STRIDE_FRAMES)
    parser.add_argument("--max_time", type=int, default=MAX_TIME)
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS)

    # Metrics / classification
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help="Decision threshold on sigmoid probability (default: 0.5)",
    )

    # Misc
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print detailed logs",
    )
    # Model variant and TruthShield ablation flags
    parser.add_argument(
        "--model_variant",
        type=str,
        default="havic_baseline",
        choices=["havic_baseline", "truthshield"],
        help="Model variant to evaluate: havic_baseline or truthshield",
    )
    parser.add_argument(
        "--use_frequency",
        action="store_true",
        default=True,
        help="Enable Frequency Artifact Branch in TruthShield",
    )
    parser.add_argument(
        "--no_use_frequency",
        dest="use_frequency",
        action="store_false",
        help="Disable Frequency Artifact Branch in TruthShield",
    )
    parser.add_argument(
        "--use_emotion",
        action="store_true",
        default=True,
        help="Enable Facial-Vocal Emotion Consistency Branch in TruthShield",
    )
    parser.add_argument(
        "--no_use_emotion",
        dest="use_emotion",
        action="store_false",
        help="Disable Facial-Vocal Emotion Consistency Branch in TruthShield",
    )
    parser.add_argument(
        "--fusion_type",
        type=str,
        default="gated_attention",
        choices=["gated_attention", "transformer", "concat_mlp"],
        help="Adaptive fusion strategy for TruthShield",
    )

    parser.add_argument(
        "--skip_video_download",
        action="store_true",
        default=False,
        help="Skip downloading/extracting video zips (use only if videos already present)",
    )

    return parser.parse_args()


def load_dataset_safely(
    dataset_name: str,
    split: str,
    streaming: bool,
    revision: Optional[str] = None,
) -> Tuple[List[Dict], List[str]]:
    """
    Load dataset via Hugging Face `datasets` library.
    Returns (list_of_rows, column_names).
    """
    from datasets import load_dataset

    print(f"[INFO] Loading dataset '{dataset_name}' (split={split}, streaming={streaming})...")
    ds = load_dataset(
        dataset_name,
        split=split,
        streaming=streaming,
        revision=revision,
        trust_remote_code=True,
    )

    if streaming:
        iterator = iter(ds)
        first_row = next(iterator)
        column_names = list(first_row.keys())
        rows = [dict(first_row)]
        rows.extend(dict(r) for r in iterator)
    else:
        column_names = list(ds.column_names)
        rows = [dict(r) for r in ds]

    print(f"[INFO] Dataset columns: {column_names}")
    print(f"[INFO] Loaded {len(rows)} samples from '{dataset_name}' [{split}]")
    return rows, column_names


def inspect_columns(rows: List[Dict], column_names: List[str]) -> Dict[str, str]:
    """
    Auto-detect required columns. Expects at least 'video_path' and 'overall_label'.
    Returns mapping from standard name -> actual column name in dataset.
    """
    mapping = {}
    for std_name, expected in REQUIRED_COLUMNS.items():
        if expected in column_names:
            mapping[std_name] = expected
        else:
            found = False
            for variant in [std_name, std_name.replace("_", ""), std_name.upper()]:
                if variant in column_names:
                    mapping[std_name] = variant
                    found = True
                    break
            if not found:
                if std_name in ("video_path", "overall_label"):
                    raise ValueError(
                        f"Required column '{std_name}' not found in dataset. "
                        f"Available: {column_names}"
                    )

    print(f"[INFO] Column mapping: {mapping}")
    return mapping


def download_and_extract_zips(
    repo_id: str,
    download_dir: Path,
    required_prefixes: List[str],
    revision: Optional[str] = None,
) -> None:
    """
    For each unique top-level directory in video paths (e.g., 'kling2.5'),
    download the corresponding '<prefix>.zip' from the HF repo and extract it.
    """
    api = HfApi()
    files = api.list_repo_files(repo_id=repo_id, revision=revision, repo_type="dataset")

    zip_files = {f for f in files if f.endswith(".zip")}
    print(f"[INFO] Found {len(zip_files)} zip file(s) in repo: {sorted(zip_files)}")

    for prefix in required_prefixes:
        zip_name = f"{prefix}.zip"
        if zip_name not in zip_files:
            print(f"[WARN] Zip file '{zip_name}' not found in repo; skipping.")
            continue

        extract_dir = download_dir / prefix
        local_zip = download_dir / zip_name

        if local_zip.exists():
            print(f"[INFO] Zip already cached: {local_zip}")
        else:
            print(f"[INFO] Downloading {zip_name}" + (f" (revision={revision})" if revision else "") + " ...")
            local_zip = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=zip_name,
                    repo_type="dataset",
                    revision=revision,
                    local_dir=str(download_dir),
                )
            )

        if extract_dir.exists() and any(extract_dir.iterdir()):
            print(f"[INFO] Already extracted: {extract_dir}")
        else:
            print(f"[INFO] Extracting {local_zip} -> {extract_dir} ...")
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(local_zip, "r") as zf:
                zf.extractall(extract_dir)


def resolve_video_paths(
    rows: List[Dict],
    col_map: Dict[str, str],
    video_root: Path,
) -> List[Dict]:
    """
    Convert dataset rows (with relative video_path like 'kling2.5/1.mp4')
    into records with absolute video paths and labels.
    """
    vp_col = col_map["video_path"]
    ol_col = col_map["overall_label"]
    al_col = col_map.get("audio_label")
    vl_col = col_map.get("visual_label")

    resolved = []
    for row in rows:
        rel_path = row[vp_col]
        abs_path = video_root / rel_path

        record = {
            "video_path": str(abs_path),
            "overall_label": int(row[ol_col]),
        }
        if al_col and al_col in row:
            record["audio_label"] = int(row[al_col])
        if vl_col and vl_col in row:
            record["visual_label"] = int(row[vl_col])

        resolved.append(record)

    return resolved


def write_bridge_csv(records: List[Dict], csv_path: Path) -> None:
    """
    Write CSV in the format expected by sliding_window_infer.py:
    video_path, overall_label (and optionally audio_label, visual_label).
    """
    if not records:
        raise ValueError("No records to write")

    fieldnames = ["video_path", "overall_label"]
    if "audio_label" in records[0]:
        fieldnames.append("audio_label")
    if "visual_label" in records[0]:
        fieldnames.append("visual_label")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"[INFO] Wrote bridge CSV ({len(records)} rows) to {csv_path}")

