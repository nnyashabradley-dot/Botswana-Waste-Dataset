"""Batch auto-cropping and zero-shot pre-labeling pipeline for raw bin scenes.

Reads uncropped scenes from ``pending_review/raw_scenes/``, runs a pluggable
open-vocabulary object detector (``dry_run``, ``yolo_world``, or
``hf_zero_shot``), crops each detected item into ``pending_review/images/``,
maps each detection to a V1 waste class, and appends schema-aligned metadata
rows to ``pending_review/metadata.csv`` for Admin Review.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PENDING_DIR = REPO_ROOT / "pending_review"
MAX_IMAGE_DIM = 1280
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

V1_CLASSES = (
    "PET",
    "HDPE",
    "Metal",
    "Paper_Cardboard",
    "Glass",
    "Organic",
    "Other",
)

# Exact column order matching data/metadata_schema.json and web_app/app.py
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
    "notes",
]

# Open-vocabulary prompts mapped to (V1 material_class, canonical snake_case item_name)
PROMPT_TO_V1: dict[str, tuple[str, str]] = {
    "plastic water bottle": ("PET", "plastic_water_bottle"),
    "plastic soda bottle": ("PET", "plastic_soda_bottle"),
    "clear plastic food tray": ("PET", "clear_plastic_tray"),
    "milk jug": ("HDPE", "milk_jug"),
    "detergent bottle": ("HDPE", "detergent_bottle"),
    "plastic shopping bag": ("HDPE", "plastic_shopping_bag"),
    "soda can": ("Metal", "soda_can"),
    "tin food can": ("Metal", "tin_food_can"),
    "aluminum foil tray": ("Metal", "aluminum_foil_tray"),
    "cardboard box": ("Paper_Cardboard", "cardboard_box"),
    "paper cup": ("Paper_Cardboard", "paper_cup"),
    "paper bag": ("Paper_Cardboard", "paper_bag"),
    "juice carton": ("Paper_Cardboard", "juice_carton"),
    "glass bottle": ("Glass", "glass_bottle"),
    "glass jar": ("Glass", "glass_jar"),
    "food scraps": ("Organic", "food_scraps"),
    "fruit peel": ("Organic", "fruit_peel"),
    "chips packet": ("Other", "chips_packet"),
    "snack wrapper": ("Other", "snack_wrapper"),
    "styrofoam container": ("Other", "styrofoam_container"),
}

DEFAULT_PROMPTS: list[str] = list(PROMPT_TO_V1.keys())


@dataclass(frozen=True)
class Detection:
    """Single detected waste item within a raw scene."""

    raw_label: str
    item_name: str
    material_class: str
    bbox: list[float]  # [x1, y1, x2, y2] in pixel coordinates
    confidence: float  # 0.0 to 1.0


class BaseDetector(Protocol):
    """Pluggable open-vocabulary object detector interface."""

    def detect(self, image: Image.Image) -> list[Detection]:
        ...


def normalize_item_name(label: str) -> str:
    """Normalize a free-text detector label into clean snake_case."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return cleaned or "waste_item"


def map_prompt_to_v1(raw_label: str) -> tuple[str, str]:
    """Map an open-vocabulary detector label to (V1 material_class, item_name)."""
    key = raw_label.strip().lower().rstrip(".")
    if key in PROMPT_TO_V1:
        return PROMPT_TO_V1[key]

    # Keyword fallback for slight detector label variations
    if any(tok in key for tok in ("pet", "water bottle", "soda bottle", "plastic bottle")):
        return "PET", normalize_item_name(key)
    if any(tok in key for tok in ("hdpe", "milk jug", "detergent", "shopping bag", "plastic bag")):
        return "HDPE", normalize_item_name(key)
    if any(tok in key for tok in ("can", "metal", "aluminum", "aluminium", "foil", "tin")):
        return "Metal", normalize_item_name(key)
    if any(tok in key for tok in ("cardboard", "paper", "carton", "box", "newspaper")):
        return "Paper_Cardboard", normalize_item_name(key)
    if any(tok in key for tok in ("glass", "jar")):
        return "Glass", normalize_item_name(key)
    if any(tok in key for tok in ("food", "peel", "organic", "fruit", "vegetable", "leaf")):
        return "Organic", normalize_item_name(key)

    return "Other", normalize_item_name(key)


# ---------------------------------------------------------------------------
# Pluggable Detector Backends
# ---------------------------------------------------------------------------
class DryRunDetector:
    """Lightweight deterministic mock detector for local testing without GPU/weights."""

    def detect(self, image: Image.Image) -> list[Detection]:
        w, h = image.size
        detections: list[Detection] = []

        # Synthetic crop 1: left-center plastic water bottle (PET)
        box1 = [round(w * 0.10, 1), round(h * 0.15, 1), round(w * 0.48, 1), round(h * 0.85, 1)]
        cls1, name1 = map_prompt_to_v1("plastic water bottle")
        detections.append(
            Detection(
                raw_label="plastic water bottle",
                item_name=name1,
                material_class=cls1,
                bbox=box1,
                confidence=0.88,
            )
        )

        # Synthetic crop 2: right-center chips packet (Other)
        box2 = [round(w * 0.52, 1), round(h * 0.20, 1), round(w * 0.90, 1), round(h * 0.82, 1)]
        cls2, name2 = map_prompt_to_v1("chips packet")
        detections.append(
            Detection(
                raw_label="chips packet",
                item_name=name2,
                material_class=cls2,
                bbox=box2,
                confidence=0.76,
            )
        )
        return detections


class YoloWorldDetector:
    """Open-vocabulary detector backed by Ultralytics YOLO-World."""

    def __init__(
        self,
        model_name: str = "yolov8s-worldv2.pt",
        prompts: list[str] | None = None,
        min_confidence: float = 0.25,
    ) -> None:
        try:
            from ultralytics import YOLOWorld  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Install it into .venv with "
                "`pip install ultralytics` or use `--backend dry_run`."
            ) from exc

        self.prompts = prompts or DEFAULT_PROMPTS
        self.min_confidence = min_confidence
        self.model = YOLOWorld(model_name)
        self.model.set_classes(self.prompts)

    def detect(self, image: Image.Image) -> list[Detection]:
        results = self.model.predict(image, conf=self.min_confidence, verbose=False)
        detections: list[Detection] = []
        for res in results:
            boxes = res.boxes
            if boxes is None:
                continue
            names = res.names
            for xyxy, cls_idx, conf in zip(
                boxes.xyxy.tolist(),
                boxes.cls.tolist(),
                boxes.conf.tolist(),
            ):
                raw_label = str(names[int(cls_idx)])
                material_class, item_name = map_prompt_to_v1(raw_label)
                score = max(0.0, min(1.0, float(conf)))
                detections.append(
                    Detection(
                        raw_label=raw_label,
                        item_name=item_name,
                        material_class=material_class,
                        bbox=[round(float(v), 1) for v in xyxy[:4]],
                        confidence=score,
                    )
                )
        return detections


class HuggingFaceZeroShotDetector:
    """Open-vocabulary detector backed by Hugging Face zero-shot-object-detection."""

    def __init__(
        self,
        model_name: str = "google/owlv2-base-patch16-ensemble",
        prompts: list[str] | None = None,
        min_confidence: float = 0.25,
    ) -> None:
        try:
            from transformers import pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Transformers is not installed. Install it into .venv with "
                "`pip install transformers torch` or use `--backend dry_run`."
            ) from exc

        self.prompts = prompts or DEFAULT_PROMPTS
        self.min_confidence = min_confidence
        self.pipe = pipeline("zero-shot-object-detection", model=model_name)

    def detect(self, image: Image.Image) -> list[Detection]:
        preds = self.pipe(image, candidate_labels=self.prompts)
        detections: list[Detection] = []
        for pred in preds:
            score = float(pred.get("score", 0.0))
            if score < self.min_confidence:
                continue
            box = pred["box"]
            raw_label = str(pred.get("label", "waste item"))
            material_class, item_name = map_prompt_to_v1(raw_label)
            detections.append(
                Detection(
                    raw_label=raw_label,
                    item_name=item_name,
                    material_class=material_class,
                    bbox=[
                        round(float(box["xmin"]), 1),
                        round(float(box["ymin"]), 1),
                        round(float(box["xmax"]), 1),
                        round(float(box["ymax"]), 1),
                    ],
                    confidence=max(0.0, min(1.0, score)),
                )
            )
        return detections


def build_detector(
    backend: str = "dry_run",
    min_confidence: float = 0.25,
    model_name: str | None = None,
) -> BaseDetector:
    """Instantiate a detector backend by name."""
    if backend == "dry_run":
        return DryRunDetector()
    if backend == "yolo_world":
        return YoloWorldDetector(
            model_name=model_name or "yolov8s-worldv2.pt",
            min_confidence=min_confidence,
        )
    if backend == "hf_zero_shot":
        return HuggingFaceZeroShotDetector(
            model_name=model_name or "google/owlv2-base-patch16-ensemble",
            min_confidence=min_confidence,
        )
    raise ValueError(f"Unsupported backend: {backend!r}. Choose dry_run, yolo_world, or hf_zero_shot.")


# ---------------------------------------------------------------------------
# Metadata CSV & Cropping Helpers
# ---------------------------------------------------------------------------
def load_metadata_df(csv_path: Path) -> pd.DataFrame:
    """Load metadata CSV preserving string columns and exact schema column order."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=METADATA_COLUMNS)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[METADATA_COLUMNS].copy()


def save_metadata_df(df: pd.DataFrame, csv_path: Path) -> None:
    """Atomically write metadata CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.reindex(columns=METADATA_COLUMNS, fill_value="")
    tmp_path = csv_path.with_suffix(".csv.tmp")
    ordered.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def clamp_and_pad_bbox(
    bbox: list[float],
    width: int,
    height: int,
    padding_ratio: float = 0.05,
) -> list[float]:
    """Expand bbox slightly by padding_ratio and clamp to image boundaries."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    pad_x = bw * padding_ratio
    pad_y = bh * padding_ratio

    cx1 = max(0.0, min(float(width), x1 - pad_x))
    cy1 = max(0.0, min(float(height), y1 - pad_y))
    cx2 = max(0.0, min(float(width), x2 + pad_x))
    cy2 = max(0.0, min(float(height), y2 + pad_y))
    return [round(cx1, 1), round(cy1, 1), round(cx2, 1), round(cy2, 1)]


def save_clean_crop(
    scene_image: Image.Image,
    bbox: list[float],
    dst_path: Path,
    max_dim: int = MAX_IMAGE_DIM,
) -> int:
    """Crop region from scene_image, strip all metadata, cap size <= max_dim, save JPEG."""
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    cropped = scene_image.crop((x1, y1, x2, y2)).convert("RGB")
    cropped.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    clean = Image.frombytes("RGB", cropped.size, cropped.tobytes())
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dst_path, format="JPEG", quality=88, optimize=True)
    return max(clean.size)


def process_raw_scenes(
    pending_dir: Path = DEFAULT_PENDING_DIR,
    detector: BaseDetector | None = None,
    padding_ratio: float = 0.05,
    min_box_px: int = 16,
    reprocess: bool = False,
) -> dict[str, Any]:
    """Detect, crop, and pre-label items from pending_review/raw_scenes/.

    Cropped images are written to ``pending_dir/images/`` and rows are appended
    to ``pending_dir/metadata.csv`` with ``review_status="pending_review"``.
    """
    active_detector = detector or DryRunDetector()
    raw_scenes_dir = pending_dir / "raw_scenes"
    crops_dir = pending_dir / "images"
    metadata_csv = pending_dir / "metadata.csv"

    if not raw_scenes_dir.exists():
        return {
            "scenes_found": 0,
            "scenes_processed": 0,
            "scenes_skipped": 0,
            "crops_created": 0,
            "created_rows": [],
        }

    scene_files = sorted(
        p for p in raw_scenes_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    df = load_metadata_df(metadata_csv)
    existing_by_filename: dict[str, dict[str, str]] = {}
    already_cropped_parents: set[str] = set()

    for _, r in df.iterrows():
        fname = str(r["file_name"]).strip()
        if fname:
            existing_by_filename[fname] = r.to_dict()
        parent_id = str(r["parent_image_id"]).strip()
        if parent_id:
            already_cropped_parents.add(parent_id)

    scenes_processed = 0
    scenes_skipped = 0
    created_rows: list[dict[str, Any]] = []

    for scene_path in scene_files:
        parent_row = existing_by_filename.get(scene_path.name)
        parent_image_id = (
            parent_row["image_id"]
            if parent_row and parent_row.get("image_id")
            else scene_path.stem
        )

        if not reprocess and parent_image_id in already_cropped_parents:
            scenes_skipped += 1
            continue

        parent_source = (
            parent_row["source"]
            if parent_row and parent_row.get("source") in ("bin_in_situ", "community_upload")
            else "community_upload"
        )
        parent_location = (
            parent_row["location"]
            if parent_row and parent_row.get("location")
            else "Gaborone"
        )
        parent_timestamp = (
            parent_row["timestamp"]
            if parent_row and parent_row.get("timestamp")
            else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
        parent_consent = (
            parent_row["cc_by_4_consent"]
            if parent_row and parent_row.get("cc_by_4_consent")
            else "True"
        )

        with Image.open(scene_path) as raw_img:
            scene_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            width, height = scene_img.size
            detections = active_detector.detect(scene_img)

            crop_idx = 0
            for det in detections:
                clamped = clamp_and_pad_bbox(det.bbox, width, height, padding_ratio=padding_ratio)
                box_w = clamped[2] - clamped[0]
                box_h = clamped[3] - clamped[1]
                if box_w < min_box_px or box_h < min_box_px:
                    continue

                crop_idx += 1
                crop_id = f"{parent_image_id}_crop{crop_idx:02d}_{uuid.uuid4().hex[:6]}"
                crop_file_name = f"{crop_id}.jpg"
                crop_path = crops_dir / crop_file_name
                longest_edge = save_clean_crop(scene_img, clamped, crop_path)

                material_class = det.material_class if det.material_class in V1_CLASSES else "Other"
                confidence = max(0.0, min(1.0, float(det.confidence)))

                crop_row: dict[str, Any] = {
                    "image_id": crop_id,
                    "file_name": crop_file_name,
                    "source": parent_source,
                    "material_class": material_class,
                    "animal_visit": "False",
                    "mass_min_g": "",
                    "mass_max_g": "",
                    "mass_estimation_method": "none",
                    "location": parent_location,
                    "timestamp": parent_timestamp,
                    "cc_by_4_consent": parent_consent,
                    "review_status": "pending_review",
                    "exif_stripped": "True",
                    "max_dimension_px": str(longest_edge),
                    "parent_image_id": parent_image_id,
                    "item_name": normalize_item_name(det.item_name),
                    "bbox": json.dumps(clamped),
                    "ai_confidence": f"{confidence:.4f}",
                    "notes": f"Auto-cropped from {scene_path.name}",
                }
                created_rows.append(crop_row)

        scenes_processed += 1
        already_cropped_parents.add(parent_image_id)

    if created_rows:
        updated_df = pd.concat([df, pd.DataFrame(created_rows)], ignore_index=True)
        save_metadata_df(updated_df, metadata_csv)

    return {
        "scenes_found": len(scene_files),
        "scenes_processed": scenes_processed,
        "scenes_skipped": scenes_skipped,
        "crops_created": len(created_rows),
        "created_rows": created_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-crop and pre-label raw waste scenes from pending_review/raw_scenes/."
    )
    parser.add_argument(
        "--pending-dir",
        type=Path,
        default=DEFAULT_PENDING_DIR,
        help="Path to pending_review directory (default: ./pending_review).",
    )
    parser.add_argument(
        "--backend",
        choices=("dry_run", "yolo_world", "hf_zero_shot"),
        default="dry_run",
        help="Detector backend to use (default: dry_run).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model ID/checkpoint override for yolo_world or hf_zero_shot.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.25,
        help="Minimum detection confidence threshold (0.0-1.0).",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.05,
        help="Fractional padding around each detected bounding box.",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Re-run detection even on scenes that already have crops in metadata.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = build_detector(
        backend=args.backend,
        min_confidence=args.min_confidence,
        model_name=args.model,
    )
    summary = process_raw_scenes(
        pending_dir=args.pending_dir,
        detector=detector,
        padding_ratio=args.padding,
        reprocess=args.reprocess,
    )
    print(
        f"[{args.backend}] Scenes found: {summary['scenes_found']} | "
        f"processed: {summary['scenes_processed']} | "
        f"skipped: {summary['scenes_skipped']} | "
        f"crops created: {summary['crops_created']}"
    )


if __name__ == "__main__":
    main()
