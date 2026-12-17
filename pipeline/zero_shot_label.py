"""Zero-shot pre-labeling pipeline for raw ``bin_in_situ`` captures.

Batch-processes raw ``bin_in_situ`` images using pluggable open-vocabulary
detectors (``yolo_world``, ``hf_zero_shot``, or ``dry_run``):
- High-confidence detections (``>= --conf-threshold``) are written to
  ``data/raw/auto_labeled_candidates.csv``.
- Low-confidence detections (``< --conf-threshold``) are cropped and routed into
  ``pending_review/`` for human review in Streamlit.

Strictly preserves source separation: non-``bin_in_situ`` rows (such as
``community_upload``) are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.auto_crop_label import (
    BaseDetector,
    IMAGE_EXTENSIONS,
    METADATA_COLUMNS,
    V1_CLASSES,
    build_detector,
    clamp_and_pad_bbox,
    load_metadata_df,
    normalize_item_name,
    save_clean_crop,
    save_metadata_df,
)

DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PENDING_DIR = REPO_ROOT / "pending_review"
DEFAULT_CANDIDATES_CSV = DEFAULT_RAW_DIR / "auto_labeled_candidates.csv"


def prelabel_in_situ_images(
    raw_dir: Path = DEFAULT_RAW_DIR,
    pending_dir: Path = DEFAULT_PENDING_DIR,
    candidates_csv: Path | None = None,
    detector: BaseDetector | None = None,
    conf_threshold: float = 0.80,
    padding_ratio: float = 0.05,
    min_box_px: int = 16,
) -> dict[str, Any]:
    """Run zero-shot pre-labeling on raw ``bin_in_situ`` images with confidence routing."""
    active_detector = detector or build_detector("dry_run")
    out_candidates_csv = candidates_csv or (raw_dir / "auto_labeled_candidates.csv")
    captures_csv = raw_dir / "bin_captures.csv"
    pending_csv = pending_dir / "metadata.csv"
    pending_images_dir = pending_dir / "images"

    if not raw_dir.exists():
        return {
            "images_scanned": 0,
            "images_processed": 0,
            "skipped_non_in_situ": 0,
            "high_confidence_count": 0,
            "low_confidence_routed": 0,
        }

    captures_df = load_metadata_df(captures_csv)
    by_filename = {
        str(r["file_name"]).strip(): r.to_dict()
        for _, r in captures_df.iterrows()
        if str(r["file_name"]).strip()
    }

    image_files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    high_conf_rows: list[dict[str, Any]] = []
    low_conf_rows: list[dict[str, Any]] = []
    skipped_non_in_situ = 0
    images_processed = 0

    for img_path in image_files:
        meta = by_filename.get(img_path.name, {})
        source = meta.get("source", "").strip() or "bin_in_situ"
        if source != "bin_in_situ":
            skipped_non_in_situ += 1
            continue

        parent_image_id = meta.get("image_id", "").strip() or img_path.stem
        location = meta.get("location", "").strip() or "Gaborone - Pilot Bin 01"
        timestamp = (
            meta.get("timestamp", "").strip()
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )

        with Image.open(img_path) as raw_img:
            scene_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            width, height = scene_img.size
            detections = active_detector.detect(scene_img)

            crop_idx = 0
            for det in detections:
                clamped = clamp_and_pad_bbox(det.bbox, width, height, padding_ratio=padding_ratio)
                if (clamped[2] - clamped[0]) < min_box_px or (clamped[3] - clamped[1]) < min_box_px:
                    continue

                crop_idx += 1
                crop_id = f"{parent_image_id}_zs{crop_idx:02d}_{uuid.uuid4().hex[:6]}"
                crop_file_name = f"{crop_id}.jpg"
                material_class = det.material_class if det.material_class in V1_CLASSES else "Other"
                confidence = max(0.0, min(1.0, float(det.confidence)))

                base_row: dict[str, Any] = {
                    "image_id": crop_id,
                    "file_name": crop_file_name,
                    "source": "bin_in_situ",
                    "material_class": material_class,
                    "animal_visit": "False",
                    "mass_min_g": "",
                    "mass_max_g": "",
                    "mass_estimation_method": "none",
                    "location": location,
                    "timestamp": timestamp,
                    "cc_by_4_consent": "True",
                    "review_status": "pending_review",
                    "exif_stripped": "True",
                    "max_dimension_px": str(max(scene_img.size)),
                    "parent_image_id": parent_image_id,
                    "item_name": normalize_item_name(det.item_name),
                    "bbox": json.dumps(clamped),
                    "ai_confidence": f"{confidence:.4f}",
                    "notes": f"zero_shot_prelabel conf={confidence:.3f}",
                }

                if confidence >= conf_threshold:
                    base_row["file_name"] = img_path.name
                    high_conf_rows.append(base_row)
                else:
                    crop_path = pending_images_dir / crop_file_name
                    longest_edge = save_clean_crop(scene_img, clamped, crop_path)
                    base_row["max_dimension_px"] = str(longest_edge)
                    base_row["notes"] = (
                        f"low_confidence_routed conf={confidence:.3f} (< {conf_threshold:.2f})"
                    )
                    low_conf_rows.append(base_row)

            # Route scenes with zero detections to pending_review/ for manual inspection
            if crop_idx == 0:
                fallback_id = f"{parent_image_id}_nodet_{uuid.uuid4().hex[:6]}"
                fallback_file = f"{fallback_id}.jpg"
                longest_edge = save_clean_crop(
                    scene_img, [0.0, 0.0, float(width), float(height)], pending_images_dir / fallback_file
                )
                low_conf_rows.append(
                    {
                        "image_id": fallback_id,
                        "file_name": fallback_file,
                        "source": "bin_in_situ",
                        "material_class": "Unlabeled",
                        "animal_visit": "False",
                        "mass_min_g": "",
                        "mass_max_g": "",
                        "mass_estimation_method": "none",
                        "location": location,
                        "timestamp": timestamp,
                        "cc_by_4_consent": "True",
                        "review_status": "pending_review",
                        "exif_stripped": "True",
                        "max_dimension_px": str(longest_edge),
                        "parent_image_id": parent_image_id,
                        "item_name": "",
                        "bbox": "",
                        "ai_confidence": "0.0000",
                        "notes": "zero_detections_routed_for_human_review",
                    }
                )

        images_processed += 1

    if high_conf_rows:
        existing_cand = load_metadata_df(out_candidates_csv)
        updated_cand = pd.concat(
            [existing_cand, pd.DataFrame(high_conf_rows, columns=METADATA_COLUMNS)],
            ignore_index=True,
        )
        save_metadata_df(updated_cand, out_candidates_csv)

    if low_conf_rows:
        existing_pending = load_metadata_df(pending_csv)
        updated_pending = pd.concat(
            [existing_pending, pd.DataFrame(low_conf_rows, columns=METADATA_COLUMNS)],
            ignore_index=True,
        )
        save_metadata_df(updated_pending, pending_csv)

    return {
        "images_scanned": len(image_files),
        "images_processed": images_processed,
        "skipped_non_in_situ": skipped_non_in_situ,
        "high_confidence_count": len(high_conf_rows),
        "low_confidence_routed": len(low_conf_rows),
        "candidates_csv": out_candidates_csv,
        "pending_csv": pending_csv,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot pre-labeling for bin_in_situ images with confidence routing."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw bin_in_situ images and bin_captures.csv (default: ./data/raw).",
    )
    parser.add_argument(
        "--pending-dir",
        type=Path,
        default=DEFAULT_PENDING_DIR,
        help="Directory for low-confidence items routed to Streamlit Admin Review (default: ./pending_review).",
    )
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=None,
        help="Output CSV for high-confidence candidates (default: <raw-dir>/auto_labeled_candidates.csv).",
    )
    parser.add_argument(
        "--backend",
        choices=("dry_run", "yolo_world", "hf_zero_shot"),
        default="dry_run",
        help="Open-vocabulary detector backend (default: dry_run).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model ID/checkpoint override for yolo_world or hf_zero_shot.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.80,
        help="Confidence threshold separating high-confidence candidates from pending_review routing (default: 0.80).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = build_detector(backend=args.backend, model_name=args.model)
    summary = prelabel_in_situ_images(
        raw_dir=args.raw_dir,
        pending_dir=args.pending_dir,
        candidates_csv=args.candidates_csv,
        detector=detector,
        conf_threshold=args.conf_threshold,
    )
    print(
        f"[{args.backend}] scanned={summary['images_scanned']} | "
        f"processed={summary['images_processed']} | "
        f"skipped_non_in_situ={summary['skipped_non_in_situ']} | "
        f"high_conf={summary['high_confidence_count']} | "
        f"routed_to_pending={summary['low_confidence_routed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
