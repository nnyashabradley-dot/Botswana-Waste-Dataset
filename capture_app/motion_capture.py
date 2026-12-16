"""Motion-triggered burst capture and local logging for the 45-degree mirror bin chamber.

Watches a configurable chute ROI for motion, captures a 3-frame burst, picks the
sharpest frame via Laplacian variance, strips EXIF/GPS metadata, resizes longest
edge <= 1280px, saves to ``data/raw/``, and appends a schema-valid row to
``data/raw/bin_captures.csv`` with ``source="bin_in_situ"``.
"""

from __future__ import annotations

import argparse
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_CSV_NAME = "bin_captures.csv"
MAX_IMAGE_DIM = 1280

# Exact schema columns matching data/metadata_schema.json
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


def compute_laplacian_sharpness(frame_bgr: np.ndarray) -> float:
    """Compute focus/sharpness metric via variance of the Laplacian."""
    if frame_bgr.ndim == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_sharpest_frame(frames: list[np.ndarray]) -> tuple[np.ndarray, int, float]:
    """Select the sharpest frame from a burst using Laplacian variance.

    Returns:
        (best_frame_bgr, best_index, best_variance_score)
    """
    if not frames:
        raise ValueError("Cannot select sharpest frame from an empty burst.")
    scores = [compute_laplacian_sharpness(f) for f in frames]
    best_idx = int(np.argmax(scores))
    return frames[best_idx], best_idx, scores[best_idx]


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    """Extract clamped (x1, y1, x2, y2) region of interest from frame."""
    if roi is None:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    return frame[y1:y2, x1:x2]


def detect_motion_in_roi(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    pixel_diff_threshold: float = 25.0,
    min_changed_ratio: float = 0.02,
) -> tuple[bool, float]:
    """Compare two consecutive frames inside the chute ROI for motion."""
    prev_roi = crop_roi(prev_frame, roi)
    curr_roi = crop_roi(curr_frame, roi)

    prev_gray = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY) if prev_roi.ndim == 3 else prev_roi
    curr_gray = cv2.cvtColor(curr_roi, cv2.COLOR_BGR2GRAY) if curr_roi.ndim == 3 else curr_roi

    diff = cv2.absdiff(prev_gray, curr_gray)
    changed_ratio = float(np.mean(diff > pixel_diff_threshold))
    return changed_ratio >= min_changed_ratio, changed_ratio


def scrub_and_save_frame(
    frame_bgr: np.ndarray,
    dst_path: Path,
    max_dim: int = MAX_IMAGE_DIM,
) -> int:
    """Convert BGR frame to RGB, strip all EXIF metadata, resize <= max_dim, save JPEG."""
    rgb_array = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb_array, mode="RGB")
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    # Rebuild from raw pixel bytes to guarantee zero EXIF/GPS metadata
    clean = Image.frombytes("RGB", img.size, img.tobytes())
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dst_path, format="JPEG", quality=88, optimize=True)
    return max(clean.size)


def append_bin_capture_row(
    file_name: str,
    image_id: str,
    max_dimension_px: int,
    location: str,
    sharpness_score: float,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    csv_name: str = DEFAULT_CSV_NAME,
) -> dict[str, Any]:
    """Append a schema-valid bin_in_situ row to data/raw/bin_captures.csv."""
    csv_path = output_dir / csv_name
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    row: dict[str, Any] = {
        "image_id": image_id,
        "file_name": file_name,
        "source": "bin_in_situ",
        "material_class": "Unlabeled",
        "animal_visit": False,
        "mass_min_g": "",
        "mass_max_g": "",
        "mass_estimation_method": "none",
        "location": location.strip() or "Gaborone - Pilot Bin 01",
        "timestamp": now_iso,
        "cc_by_4_consent": True,
        "review_status": "pending_review",
        "exif_stripped": True,
        "max_dimension_px": max_dimension_px,
        "parent_image_id": "",
        "item_name": "",
        "bbox": "",
        "ai_confidence": "",
        "notes": f"burst_sharpest laplacian_var={sharpness_score:.2f}",
    }

    if csv_path.exists() and csv_path.stat().st_size > 0:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        for col in METADATA_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        df = df[METADATA_COLUMNS]
    else:
        df = pd.DataFrame(columns=METADATA_COLUMNS)

    normalized = {col: ("" if row.get(col) is None else str(row.get(col))) for col in METADATA_COLUMNS}
    updated = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    updated.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)
    return row


def process_burst_and_log(
    burst_frames: list[np.ndarray],
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    location: str = "Gaborone - Pilot Bin 01",
    max_dim: int = MAX_IMAGE_DIM,
) -> dict[str, Any]:
    """Pick sharpest frame from a burst, save scrubbed image, and append CSV log."""
    best_frame, best_idx, sharpness = select_sharpest_frame(burst_frames)
    now_utc = datetime.now(timezone.utc)
    image_id = f"bin_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    file_name = f"{image_id}.jpg"
    dst_path = output_dir / file_name

    longest_edge = scrub_and_save_frame(best_frame, dst_path, max_dim=max_dim)
    row = append_bin_capture_row(
        file_name=file_name,
        image_id=image_id,
        max_dimension_px=longest_edge,
        location=location,
        sharpness_score=sharpness,
        output_dir=output_dir,
    )
    return {
        "row": row,
        "image_path": dst_path,
        "selected_burst_index": best_idx,
        "sharpness_score": sharpness,
    }


def generate_synthetic_burst(size: tuple[int, int] = (1600, 1200)) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build a synthetic empty chute background and 3-frame drop burst (1 sharp + 2 blurred)."""
    w, h = size
    bg = np.full((h, w, 3), 210, dtype=np.uint8)
    # Draw subtle bin chute floor grid
    cv2.rectangle(bg, (int(w * 0.1), int(h * 0.1)), (int(w * 0.9), int(h * 0.9)), (180, 180, 180), 4)

    # Sharp frame with crisp synthetic bottle silhouette & high-contrast label edges
    sharp = bg.copy()
    cv2.rectangle(sharp, (int(w * 0.35), int(h * 0.25)), (int(w * 0.55), int(h * 0.75)), (40, 140, 220), -1)
    cv2.rectangle(sharp, (int(w * 0.35), int(h * 0.40)), (int(w * 0.55), int(h * 0.58)), (250, 250, 250), -1)
    cv2.putText(
        sharp,
        "PET 500ML",
        (int(w * 0.37), int(h * 0.52)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (20, 20, 180),
        4,
    )
    # Mirror reflection on right side
    cv2.rectangle(sharp, (int(w * 0.65), int(h * 0.28)), (int(w * 0.80), int(h * 0.74)), (45, 130, 200), -1)

    blur_mild = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    blur_heavy = cv2.GaussianBlur(sharp, (31, 31), 12.0)
    return bg, [blur_heavy, sharp, blur_mild]


def run_synthetic_test(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    location: str = "Gaborone - Synthetic Test Bin",
) -> dict[str, Any]:
    """Run an end-to-end headless motion detection + 3-frame burst selection test."""
    bg, burst = generate_synthetic_burst()
    h, w = bg.shape[:2]
    roi = (int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9))

    triggered, changed_ratio = detect_motion_in_roi(bg, burst[0], roi=roi)
    if not triggered:
        raise RuntimeError(f"Synthetic motion trigger unexpectedly failed (changed_ratio={changed_ratio:.4f}).")

    result = process_burst_and_log(burst, output_dir=output_dir, location=location)
    result["motion_changed_ratio"] = changed_ratio
    return result


def run_mock_image_capture(
    mock_image_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    location: str = "Gaborone - Mock Bin",
) -> dict[str, Any]:
    """Simulate a 3-frame burst from an existing local image (sharp + 2 blurred variants)."""
    frame = cv2.imread(str(mock_image_path))
    if frame is None:
        raise FileNotFoundError(f"Could not read mock image at: {mock_image_path}")
    burst = [
        cv2.GaussianBlur(frame, (21, 21), 8.0),
        frame,
        cv2.GaussianBlur(frame, (11, 11), 3.0),
    ]
    return process_burst_and_log(burst, output_dir=output_dir, location=location)


def parse_roi(roi_str: str | None) -> tuple[int, int, int, int] | None:
    if not roi_str:
        return None
    parts = [int(p.strip()) for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must have 4 comma-separated integers: x1,y1,x2,y2")
    return parts[0], parts[1], parts[2], parts[3]


def run_camera_loop(
    source: int | str = 0,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    location: str = "Gaborone - Pilot Bin 01",
    roi: tuple[int, int, int, int] | None = None,
    burst_size: int = 3,
    min_changed_ratio: float = 0.02,
    max_events: int | None = None,
) -> int:
    """Continuously monitor a webcam/IP stream for chute motion and log bursts."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")

    captured_events = 0
    prev_frame: np.ndarray | None = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if prev_frame is not None:
                triggered, ratio = detect_motion_in_roi(
                    prev_frame,
                    frame,
                    roi=roi,
                    min_changed_ratio=min_changed_ratio,
                )
                if triggered:
                    burst = [frame]
                    for _ in range(max(0, burst_size - 1)):
                        ok_b, f_b = cap.read()
                        if ok_b:
                            burst.append(f_b)
                    result = process_burst_and_log(
                        burst,
                        output_dir=output_dir,
                        location=location,
                    )
                    captured_events += 1
                    print(
                        f"Captured event #{captured_events}: {result['row']['file_name']} "
                        f"(ratio={ratio:.3f}, sharpness={result['sharpness_score']:.1f})"
                    )
                    if max_events is not None and captured_events >= max_events:
                        break
                    prev_frame = burst[-1]
                    continue
            prev_frame = frame
    finally:
        cap.release()
    return captured_events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Motion-triggered 3-frame burst capture for the Botswana Waste Dataset bin chamber."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g., 0) or RTSP/HTTP stream URL (default: 0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for scrubbed captures and bin_captures.csv (default: ./data/raw).",
    )
    parser.add_argument(
        "--location",
        type=str,
        default="Gaborone - Pilot Bin 01",
        help="Coarse bin deployment location label.",
    )
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Optional chute ROI as x1,y1,x2,y2 pixel coordinates.",
    )
    parser.add_argument(
        "--burst-size",
        type=int,
        default=3,
        help="Number of frames per motion-triggered burst (default: 3).",
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.02,
        help="Minimum fraction of changed pixels in ROI to trigger burst (default: 0.02).",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Optional maximum number of capture events before exiting.",
    )
    parser.add_argument(
        "--mock-image",
        type=Path,
        default=None,
        help="Run a single headless burst test using a local image file instead of a camera.",
    )
    parser.add_argument(
        "--synthetic-test",
        action="store_true",
        help="Run a headless synthetic motion + 3-frame burst test without a camera.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.synthetic_test:
        res = run_synthetic_test(output_dir=args.output_dir, location=args.location)
        print(
            f"[synthetic-test] Saved {res['row']['file_name']} "
            f"(burst_idx={res['selected_burst_index']}, sharpness={res['sharpness_score']:.1f}, "
            f"source={res['row']['source']})"
        )
        return 0

    if args.mock_image is not None:
        res = run_mock_image_capture(
            mock_image_path=args.mock_image,
            output_dir=args.output_dir,
            location=args.location,
        )
        print(
            f"[mock-image] Saved {res['row']['file_name']} "
            f"(burst_idx={res['selected_burst_index']}, sharpness={res['sharpness_score']:.1f}, "
            f"source={res['row']['source']})"
        )
        return 0

    cam_source: int | str = int(args.source) if str(args.source).isdigit() else str(args.source)
    count = run_camera_loop(
        source=cam_source,
        output_dir=args.output_dir,
        location=args.location,
        roi=parse_roi(args.roi),
        burst_size=args.burst_size,
        min_changed_ratio=args.motion_threshold,
        max_events=args.max_events,
    )
    print(f"Camera capture exited after {count} event(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
