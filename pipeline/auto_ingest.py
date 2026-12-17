"""Autonomous ingestion, quality gating, and promotion pipeline.

Pulls pending community uploads from ``HF_STAGING_REPO`` (or an offline
``--local-dir``), runs automated quality gates:
  1. Blur check via OpenCV Laplacian variance (``--min-sharpness``)
  2. Perceptual duplicate check via 64-bit dHash (``--max-hamming``)
  3. Optional open-vocabulary waste detection (``none``, ``dry_run``,
     ``yolo_world``, or ``hf_zero_shot``)

Promotes passing scenes to ``raw_images/`` and high-confidence labeled items
(``>= --auto-approve-conf``) to the approved dataset with
``review_status="auto_approved"``, while leaving borderline items in staging
for Community Verification. Strictly preserves ``source`` separation
(``community_upload`` vs. ``bin_in_situ``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.auto_crop_label import (
    BaseDetector,
    IMAGE_EXTENSIONS,
    V1_CLASSES,
    build_detector,
    clamp_and_pad_bbox,
    normalize_item_name,
    save_clean_crop,
)

DEFAULT_PENDING_DIR = REPO_ROOT / "pending_review"
DEFAULT_APPROVED_DIR = REPO_ROOT / "approved"
DEFAULT_HF_DATASET_REPO = "Nyasha7ngorima/Botswana-Waste-Dataset"

METADATA_COLUMNS = [
    "image_id",
    "file_name",
    "source",
    "material_class",
    "animal_visit",
    "mass_min_g",
    "mass_max_g",
    "mass_estimation_method",
    "location",
    "timestamp",
    "cc_by_4_consent",
    "review_status",
    "exif_stripped",
    "max_dimension_px",
    "parent_image_id",
    "item_name",
    "bbox",
    "ai_confidence",
    "image_dhash",
    "verification_votes",
    "spam_flags",
    "notes",
]

RAW_METADATA_COLUMNS = [
    "image_id",
    "file_name",
    "source",
    "material_class",
    "animal_visit",
    "mass_min_g",
    "mass_max_g",
    "mass_estimation_method",
    "location",
    "timestamp",
    "cc_by_4_consent",
    "review_status",
    "exif_stripped",
    "max_dimension_px",
    "image_dhash",
    "notes",
]

PLACEHOLDER_SECRETS = {
    "",
    "your_huggingface_token_here",
    "change_me_strong_password",
    "your_username/botswana-waste-dataset",
}


def is_configured(value: str | None) -> bool:
    """Return True if an env variable is non-empty and not an example placeholder."""
    return bool(value and value.strip() and value.strip() not in PLACEHOLDER_SECRETS)


# ---------------------------------------------------------------------------
# Quality Gates: Laplacian Blur + 64-bit Perceptual dHash
# ---------------------------------------------------------------------------
def compute_laplacian_sharpness(image_path: Path) -> float:
    """Return OpenCV Laplacian variance sharpness score for an image file."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image for sharpness check: {image_path}")
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def compute_image_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (16-char lowercase hex)."""
    gray = ImageOps.exif_transpose(image).convert("L")
    resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    hex_len = (hash_size * hash_size) // 4
    return f"{value:0{hex_len}x}"


def compute_file_dhash(image_path: Path, hash_size: int = 8) -> str:
    """Compute perceptual dHash directly from an image path."""
    with Image.open(image_path) as img:
        return compute_image_dhash(img, hash_size=hash_size)


def dhash_hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute Hamming distance between two hex dHash strings."""
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def is_duplicate_dhash(
    candidate_hash: str,
    known_hashes: set[str],
    max_hamming: int = 4,
) -> bool:
    """Return True if candidate_hash matches any known hash within max_hamming bits."""
    if not candidate_hash:
        return False
    if candidate_hash in known_hashes:
        return True
    for known in known_hashes:
        if len(known) == len(candidate_hash):
            try:
                if dhash_hamming_distance(candidate_hash, known) <= max_hamming:
                    return True
            except ValueError:
                continue
    return False


# ---------------------------------------------------------------------------
# CSV & Staging Helpers
# ---------------------------------------------------------------------------
def load_df(csv_path: Path, columns: list[str]) -> pd.DataFrame:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    return df[columns].copy()


def save_df(df: pd.DataFrame, csv_path: Path, columns: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.reindex(columns=columns, fill_value="")
    tmp_path = csv_path.with_suffix(".csv.tmp")
    ordered.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        text = str(val).strip()
        return int(float(text)) if text else default
    except (ValueError, TypeError):
        return default


def _safe_float(val: Any) -> float | None:
    try:
        text = str(val).strip()
        return float(text) if text else None
    except (ValueError, TypeError):
        return None


def _resolve_pending_path(row: dict[str, str], pending_dir: Path) -> Path | None:
    safe_name = Path(str(row.get("file_name", ""))).name
    if not safe_name:
        return None
    is_crop = bool(str(row.get("parent_image_id", "")).strip())
    candidates = (
        [pending_dir / "images" / safe_name, pending_dir / "raw_scenes" / safe_name, pending_dir / safe_name]
        if is_crop
        else [pending_dir / "raw_scenes" / safe_name, pending_dir / "images" / safe_name, pending_dir / safe_name]
    )
    for p in candidates:
        if p.exists():
            return p
    return None


def collect_known_hashes(
    approved_dir: Path,
    extra_dfs: list[pd.DataFrame] | None = None,
) -> set[str]:
    """Collect all previously ingested dHashes from approved and raw_images metadata."""
    hashes: set[str] = set()
    dfs: list[pd.DataFrame] = [
        load_df(approved_dir / "metadata.csv", METADATA_COLUMNS),
        load_df(approved_dir / "raw_images" / "metadata.csv", RAW_METADATA_COLUMNS),
    ]
    if extra_dfs:
        dfs.extend(extra_dfs)

    for df in dfs:
        if "image_dhash" in df.columns:
            for h in df["image_dhash"].tolist():
                clean = str(h).strip().lower()
                if clean:
                    hashes.add(clean)

    # Also hash any approved image files missing an image_dhash column entry
    for folder in (approved_dir / "images", approved_dir / "raw_images"):
        if folder.exists():
            for p in folder.iterdir():
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                    try:
                        hashes.add(compute_file_dhash(p))
                    except Exception:
                        continue
    return hashes


def _discover_untracked_raw_scenes(
    pending_dir: Path,
    pending_df: pd.DataFrame,
) -> pd.DataFrame:
    """Include any image in pending_review/raw_scenes/ missing a metadata.csv row."""
    raw_dir = pending_dir / "raw_scenes"
    if not raw_dir.exists():
        return pending_df

    tracked_names = {str(n).strip() for n in pending_df["file_name"].tolist() if str(n).strip()}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    extra_rows: list[dict[str, Any]] = []

    for p in sorted(raw_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.name not in tracked_names:
            with Image.open(p) as im:
                longest = max(im.size)
            extra_rows.append(
                {
                    "image_id": p.stem,
                    "file_name": p.name,
                    "source": "community_upload",
                    "material_class": "Unlabeled",
                    "animal_visit": "False",
                    "mass_min_g": "",
                    "mass_max_g": "",
                    "mass_estimation_method": "none",
                    "location": "Gaborone",
                    "timestamp": now_iso,
                    "cc_by_4_consent": "True",
                    "review_status": "pending_review",
                    "exif_stripped": "True",
                    "max_dimension_px": str(longest),
                    "parent_image_id": "",
                    "item_name": "",
                    "bbox": "",
                    "ai_confidence": "",
                    "image_dhash": "",
                    "verification_votes": "0",
                    "spam_flags": "0",
                    "notes": "",
                }
            )

    if not extra_rows:
        return pending_df
    return pd.concat([pending_df, pd.DataFrame(extra_rows, columns=METADATA_COLUMNS)], ignore_index=True)


# ---------------------------------------------------------------------------
# Core Autonomous Ingestion Engine
# ---------------------------------------------------------------------------
def ingest_pending_directory(
    pending_dir: Path,
    approved_dir: Path,
    detector: BaseDetector | None = None,
    min_sharpness: float = 35.0,
    max_hamming: int = 4,
    auto_approve_conf: float = 0.85,
    padding_ratio: float = 0.05,
    min_box_px: int = 16,
    dry_run: bool = False,
    known_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Run blur, dHash duplicate, and optional detector gates over a local pending_review/ dir.

    Returns a detailed summary dict including promoted file paths and counts.
    """
    pending_csv = pending_dir / "metadata.csv"
    pending_df = _discover_untracked_raw_scenes(pending_dir, load_df(pending_csv, METADATA_COLUMNS))

    active_hashes = set(known_hashes) if known_hashes is not None else collect_known_hashes(approved_dir)

    approved_df = load_df(approved_dir / "metadata.csv", METADATA_COLUMNS)
    raw_df = load_df(approved_dir / "raw_images" / "metadata.csv", RAW_METADATA_COLUMNS)

    new_approved_rows: list[dict[str, str]] = []
    new_raw_rows: list[dict[str, str]] = []
    remaining_pending_rows: list[dict[str, str]] = []

    promoted_approved_files: list[Path] = []
    promoted_raw_files: list[Path] = []

    rejected_blur: list[str] = []
    rejected_duplicate: list[str] = []
    skipped_spam: list[str] = []
    borderline_items: list[str] = []

    for _, raw_series in pending_df.iterrows():
        row = {col: str(raw_series.get(col, "")) for col in METADATA_COLUMNS}
        image_id = row["image_id"] or Path(row["file_name"]).stem
        img_path = _resolve_pending_path(row, pending_dir)

        if img_path is None or not img_path.exists():
            continue

        # Preserve strict source separation
        source = row["source"].strip()
        if source not in ("bin_in_situ", "community_upload"):
            source = "community_upload"
        row["source"] = source

        # Skip items hidden by community spam flags (>= 2)
        if _safe_int(row.get("spam_flags", 0)) >= 2:
            skipped_spam.append(row["file_name"])
            remaining_pending_rows.append(row)
            continue

        # Gate 1: Blur check via OpenCV Laplacian variance
        sharpness = compute_laplacian_sharpness(img_path)
        if sharpness < min_sharpness:
            rejected_blur.append(row["file_name"])
            if not dry_run:
                img_path.unlink(missing_ok=True)
            continue

        # Gate 2: Perceptual duplicate check (64-bit dHash)
        dhash = compute_file_dhash(img_path)
        if is_duplicate_dhash(dhash, active_hashes, max_hamming=max_hamming):
            rejected_duplicate.append(row["file_name"])
            if not dry_run:
                img_path.unlink(missing_ok=True)
            continue

        row["image_dhash"] = dhash
        active_hashes.add(dhash)

        safe_name = Path(row["file_name"]).name
        is_unlabeled_scene = (
            row["material_class"].strip() in ("", "Unlabeled")
            and not row["parent_image_id"].strip()
        )

        # Gate 3: Optional waste detector check + confidence routing
        if detector is not None and is_unlabeled_scene:
            with Image.open(img_path) as raw_im:
                scene_im = ImageOps.exif_transpose(raw_im).convert("RGB")
                width, height = scene_im.size
                detections = detector.detect(scene_im)

                if not detections:
                    # Borderline: no waste detected — leave in staging for Community Verify
                    borderline_items.append(safe_name)
                    remaining_pending_rows.append(row)
                    continue

                # Clean scene passed blur + dhash + waste presence -> promote scene to raw_images/
                raw_entry = {col: row.get(col, "") for col in RAW_METADATA_COLUMNS}
                raw_entry["material_class"] = "Unlabeled"
                raw_entry["review_status"] = "pending_review"
                raw_entry["image_dhash"] = dhash
                new_raw_rows.append(raw_entry)

                dst_raw_path = approved_dir / "raw_images" / safe_name
                if not dry_run:
                    dst_raw_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(img_path, dst_raw_path)
                    promoted_raw_files.append(dst_raw_path)

                # Route each detected item by --auto-approve-conf
                crop_idx = 0
                for det in detections:
                    clamped = clamp_and_pad_bbox(det.bbox, width, height, padding_ratio=padding_ratio)
                    if (clamped[2] - clamped[0]) < min_box_px or (clamped[3] - clamped[1]) < min_box_px:
                        continue

                    crop_idx += 1
                    crop_id = f"{image_id}_auto{crop_idx:02d}_{uuid.uuid4().hex[:6]}"
                    crop_name = f"{crop_id}.jpg"
                    mat_class = det.material_class if det.material_class in V1_CLASSES else "Other"
                    conf = max(0.0, min(1.0, float(det.confidence)))

                    crop_row: dict[str, str] = {
                        "image_id": crop_id,
                        "file_name": crop_name,
                        "source": source,
                        "material_class": mat_class,
                        "animal_visit": row.get("animal_visit", "False") or "False",
                        "mass_min_g": "",
                        "mass_max_g": "",
                        "mass_estimation_method": "none",
                        "location": row.get("location", "Gaborone") or "Gaborone",
                        "timestamp": row.get("timestamp", "") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "cc_by_4_consent": row.get("cc_by_4_consent", "True") or "True",
                        "review_status": "auto_approved" if conf >= auto_approve_conf else "pending_review",
                        "exif_stripped": "True",
                        "max_dimension_px": row.get("max_dimension_px", "1280") or "1280",
                        "parent_image_id": image_id,
                        "item_name": normalize_item_name(det.item_name),
                        "bbox": json.dumps(clamped),
                        "ai_confidence": f"{conf:.4f}",
                        "image_dhash": "",
                        "verification_votes": "0",
                        "spam_flags": "0",
                        "notes": f"auto_ingest conf={conf:.3f}",
                    }

                    if conf >= auto_approve_conf:
                        dst_crop = approved_dir / "images" / crop_name
                        if not dry_run:
                            longest = save_clean_crop(scene_im, clamped, dst_crop)
                            crop_row["max_dimension_px"] = str(longest)
                            crop_row["image_dhash"] = compute_file_dhash(dst_crop)
                            active_hashes.add(crop_row["image_dhash"])
                            promoted_approved_files.append(dst_crop)
                        new_approved_rows.append(crop_row)
                    else:
                        dst_pending_crop = pending_dir / "images" / crop_name
                        if not dry_run:
                            longest = save_clean_crop(scene_im, clamped, dst_pending_crop)
                            crop_row["max_dimension_px"] = str(longest)
                            crop_row["image_dhash"] = compute_file_dhash(dst_pending_crop)
                        borderline_items.append(crop_name)
                        remaining_pending_rows.append(crop_row)

            if not dry_run:
                img_path.unlink(missing_ok=True)
            continue

        # Detector-free routing (or already-cropped/pre-labeled item in staging)
        existing_conf = _safe_float(row.get("ai_confidence", ""))
        has_v1_label = row["material_class"].strip() in V1_CLASSES

        if has_v1_label and existing_conf is not None and existing_conf >= auto_approve_conf:
            row["review_status"] = "auto_approved"
            dst_approved = approved_dir / "images" / safe_name
            if not dry_run:
                dst_approved.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(img_path), str(dst_approved))
                promoted_approved_files.append(dst_approved)
            new_approved_rows.append(row)
        elif is_unlabeled_scene:
            # Clean raw scene passes blur + dhash -> promote to raw_images/
            raw_entry = {col: row.get(col, "") for col in RAW_METADATA_COLUMNS}
            raw_entry["material_class"] = "Unlabeled"
            raw_entry["review_status"] = "pending_review"
            raw_entry["image_dhash"] = dhash
            dst_raw = approved_dir / "raw_images" / safe_name
            if not dry_run:
                dst_raw.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(img_path), str(dst_raw))
                promoted_raw_files.append(dst_raw)
            new_raw_rows.append(raw_entry)
        else:
            # Borderline labeled item (< auto_approve_conf or no confidence) stays for Community Verify
            borderline_items.append(safe_name)
            remaining_pending_rows.append(row)

    if not dry_run:
        if new_approved_rows:
            merged_approved = pd.concat(
                [approved_df, pd.DataFrame(new_approved_rows, columns=METADATA_COLUMNS)],
                ignore_index=True,
            ).drop_duplicates(subset=["image_id"], keep="last")
            save_df(merged_approved, approved_dir / "metadata.csv", METADATA_COLUMNS)

        if new_raw_rows:
            merged_raw = pd.concat(
                [raw_df, pd.DataFrame(new_raw_rows, columns=RAW_METADATA_COLUMNS)],
                ignore_index=True,
            ).drop_duplicates(subset=["file_name"], keep="last")
            save_df(merged_raw, approved_dir / "raw_images" / "metadata.csv", RAW_METADATA_COLUMNS)

        remaining_df = (
            pd.DataFrame(remaining_pending_rows, columns=METADATA_COLUMNS)
            if remaining_pending_rows
            else pd.DataFrame(columns=METADATA_COLUMNS)
        )
        save_df(remaining_df, pending_csv, METADATA_COLUMNS)

    return {
        "dry_run": dry_run,
        "processed_total": len(pending_df),
        "rejected_blur": rejected_blur,
        "rejected_duplicate": rejected_duplicate,
        "skipped_spam": skipped_spam,
        "promoted_raw_count": len(new_raw_rows),
        "auto_approved_count": len(new_approved_rows),
        "borderline_count": len(borderline_items),
        "promoted_approved_files": promoted_approved_files,
        "promoted_raw_files": promoted_raw_files,
        "new_approved_rows": new_approved_rows,
        "new_raw_rows": new_raw_rows,
        "borderline_items": borderline_items,
    }


# ---------------------------------------------------------------------------
# Remote Hugging Face Staging <-> Public Dataset Sync
# ---------------------------------------------------------------------------
def _download_remote_csv(repo_id: str, filename: str, token: str, columns: list[str]) -> pd.DataFrame:
    try:
        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            token=token,
        )
        return load_df(Path(local), columns)
    except Exception:
        return pd.DataFrame(columns=columns)


def run_remote_ingest(
    hf_token: str,
    hf_dataset_repo: str,
    hf_staging_repo: str,
    detector: BaseDetector | None = None,
    min_sharpness: float = 35.0,
    max_hamming: int = 4,
    auto_approve_conf: float = 0.85,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Pull pending uploads from HF_STAGING_REPO, run gates, and publish to HF_DATASET_REPO."""
    missing = []
    if not is_configured(hf_token):
        missing.append("HF_TOKEN")
    if not is_configured(hf_dataset_repo):
        missing.append("HF_DATASET_REPO")
    if not is_configured(hf_staging_repo):
        missing.append("HF_STAGING_REPO")
    if missing:
        return {
            "skipped_missing_secrets": True,
            "missing_secrets": missing,
        }

    if hf_staging_repo.strip().lower() == hf_dataset_repo.strip().lower():
        raise ValueError(
            "HF_STAGING_REPO must be a separate PRIVATE repository, not equal to public HF_DATASET_REPO."
        )

    api = HfApi(token=hf_token)

    with tempfile.TemporaryDirectory() as tmp:
        work_root = Path(tmp)
        staging_snapshot = work_root / "staging"
        approved_local = work_root / "approved"

        snapshot_download(
            repo_id=hf_staging_repo,
            repo_type="dataset",
            local_dir=str(staging_snapshot),
            allow_patterns=["pending_review/**"],
            token=hf_token,
        )

        pending_dir = staging_snapshot / "pending_review"
        remote_approved_df = _download_remote_csv(hf_dataset_repo, "metadata.csv", hf_token, METADATA_COLUMNS)
        remote_raw_df = _download_remote_csv(hf_dataset_repo, "raw_images/metadata.csv", hf_token, RAW_METADATA_COLUMNS)

        if not remote_approved_df.empty:
            save_df(remote_approved_df, approved_local / "metadata.csv", METADATA_COLUMNS)
        if not remote_raw_df.empty:
            save_df(remote_raw_df, approved_local / "raw_images" / "metadata.csv", RAW_METADATA_COLUMNS)

        known_hashes = collect_known_hashes(approved_local, extra_dfs=[remote_approved_df, remote_raw_df])

        summary = ingest_pending_directory(
            pending_dir=pending_dir,
            approved_dir=approved_local,
            detector=detector,
            min_sharpness=min_sharpness,
            max_hamming=max_hamming,
            auto_approve_conf=auto_approve_conf,
            dry_run=dry_run,
            known_hashes=known_hashes,
        )

        if not dry_run:
            # 1. Push clean promoted scenes to raw_images/
            if summary["promoted_raw_count"] > 0:
                api.upload_folder(
                    folder_path=str(approved_local / "raw_images"),
                    path_in_repo="raw_images",
                    repo_id=hf_dataset_repo,
                    repo_type="dataset",
                    allow_patterns=["*.jpg", "*.jpeg", "*.png", "metadata.csv"],
                    commit_message=f"auto_ingest: add {summary['promoted_raw_count']} raw scene(s)",
                )

            # 2. Push high-confidence auto_approved items to data/images/ + metadata.csv
            if summary["auto_approved_count"] > 0:
                for img_file in summary["promoted_approved_files"]:
                    api.upload_file(
                        path_or_fileobj=str(img_file),
                        path_in_repo=f"data/images/{img_file.name}",
                        repo_id=hf_dataset_repo,
                        repo_type="dataset",
                        commit_message=f"auto_ingest: auto-approve {img_file.name}",
                    )
                api.upload_file(
                    path_or_fileobj=str(approved_local / "metadata.csv"),
                    path_in_repo="metadata.csv",
                    repo_id=hf_dataset_repo,
                    repo_type="dataset",
                    commit_message=(
                        f"auto_ingest: update metadata.csv (+{summary['auto_approved_count']} auto_approved)"
                    ),
                )

            # 3. Sync updated pending_review/metadata.csv (borderline items) back to private staging
            if (pending_dir / "metadata.csv").exists():
                api.upload_file(
                    path_or_fileobj=str(pending_dir / "metadata.csv"),
                    path_in_repo="pending_review/metadata.csv",
                    repo_id=hf_staging_repo,
                    repo_type="dataset",
                    commit_message="auto_ingest: update pending_review/metadata.csv after quality gates",
                )

        summary["skipped_missing_secrets"] = False
        return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous quality-gated ingestion pipeline for Botswana Waste Dataset."
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Offline mode: read pending uploads from this local pending_review/ directory instead of HF_STAGING_REPO.",
    )
    parser.add_argument(
        "--approved-dir",
        type=Path,
        default=DEFAULT_APPROVED_DIR,
        help="Local approved output directory when using --local-dir (default: ./approved).",
    )
    parser.add_argument(
        "--detector",
        choices=("none", "dry_run", "yolo_world", "hf_zero_shot"),
        default="none",
        help="Optional waste detection backend (default: none).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override for yolo_world or hf_zero_shot.",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=35.0,
        help="Minimum Laplacian variance sharpness score; blurrier images are rejected (default: 35.0).",
    )
    parser.add_argument(
        "--max-hamming",
        type=int,
        default=4,
        help="Max 64-bit dHash Hamming distance to treat images as duplicates (default: 4).",
    )
    parser.add_argument(
        "--auto-approve-conf",
        type=float,
        default=0.85,
        help="Minimum AI confidence required for review_status='auto_approved' (default: 0.85).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all quality gates and report decisions without writing or uploading files.",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(REPO_ROOT / ".env", override=False)
    args = parse_args()

    detector = None if args.detector == "none" else build_detector(args.detector, model_name=args.model)

    if args.local_dir is not None:
        summary = ingest_pending_directory(
            pending_dir=args.local_dir,
            approved_dir=args.approved_dir,
            detector=detector,
            min_sharpness=args.min_sharpness,
            max_hamming=args.max_hamming,
            auto_approve_conf=args.auto_approve_conf,
            dry_run=args.dry_run,
        )
        prefix = "[DRY RUN | local]" if args.dry_run else "[local]"
        print(
            f"{prefix} scanned={summary['processed_total']} | "
            f"raw_promoted={summary['promoted_raw_count']} | "
            f"auto_approved={summary['auto_approved_count']} | "
            f"borderline={summary['borderline_count']} | "
            f"blur_rejected={len(summary['rejected_blur'])} | "
            f"dup_rejected={len(summary['rejected_duplicate'])}"
        )
        return 0

    hf_token = os.getenv("HF_TOKEN", "").strip()
    hf_dataset_repo = os.getenv("HF_DATASET_REPO", "").strip()
    hf_staging_repo = os.getenv("HF_STAGING_REPO", "").strip()

    result = run_remote_ingest(
        hf_token=hf_token,
        hf_dataset_repo=hf_dataset_repo,
        hf_staging_repo=hf_staging_repo,
        detector=detector,
        min_sharpness=args.min_sharpness,
        max_hamming=args.max_hamming,
        auto_approve_conf=args.auto_approve_conf,
        dry_run=args.dry_run,
    )

    if result.get("skipped_missing_secrets"):
        missing_str = ", ".join(result["missing_secrets"])
        print(
            f"Skipping remote auto-ingest: secret(s) not configured yet ({missing_str}). "
            "Set HF_TOKEN, HF_DATASET_REPO, and HF_STAGING_REPO in .env or GitHub Actions Secrets, "
            "or run with --local-dir for offline testing."
        )
        return 0

    prefix = "[DRY RUN | remote]" if args.dry_run else "[remote]"
    print(
        f"{prefix} scanned={result['processed_total']} | "
        f"raw_promoted={result['promoted_raw_count']} | "
        f"auto_approved={result['auto_approved_count']} | "
        f"borderline={result['borderline_count']} | "
        f"blur_rejected={len(result['rejected_blur'])} | "
        f"dup_rejected={len(result['rejected_duplicate'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
