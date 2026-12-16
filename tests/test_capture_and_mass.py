"""Tests for Milestone 1: motion_capture.py and mass_estimation.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from capture_app import motion_capture  # noqa: E402
from pipeline import mass_estimation  # noqa: E402


def _load_schema() -> dict:
    return json.loads((REPO_ROOT / "data" / "metadata_schema.json").read_text(encoding="utf-8"))


def test_laplacian_sharpness_selects_sharpest_frame() -> None:
    _, burst = motion_capture.generate_synthetic_burst(size=(800, 600))
    # burst is [blur_heavy, sharp, blur_mild]
    best_frame, best_idx, best_score = motion_capture.select_sharpest_frame(burst)
    assert best_idx == 1
    assert best_frame.shape == burst[1].shape
    assert best_score > motion_capture.compute_laplacian_sharpness(burst[0])
    assert best_score > motion_capture.compute_laplacian_sharpness(burst[2])


def test_synthetic_motion_capture_saves_scrubbed_image_and_valid_schema(tmp_path: Path) -> None:
    out_dir = tmp_path / "raw"
    res = motion_capture.run_synthetic_test(output_dir=out_dir, location="Gaborone - UB Campus")

    img_path = res["image_path"]
    row = res["row"]
    assert img_path.exists()
    assert (out_dir / "bin_captures.csv").exists()
    assert res["selected_burst_index"] == 1
    assert row["source"] == "bin_in_situ"
    assert row["material_class"] == "Unlabeled"
    assert row["review_status"] == "pending_review"

    with Image.open(img_path) as img:
        assert img.mode == "RGB"
        assert max(img.size) == 1280  # 1600x1200 downsized to <= 1280px
        assert len(img.getexif()) == 0

    # Validate row against data/metadata_schema.json
    schema_row = {
        "image_id": row["image_id"],
        "file_name": row["file_name"],
        "source": row["source"],
        "material_class": row["material_class"],
        "animal_visit": bool(row["animal_visit"]),
        "mass_min_g": None,
        "mass_max_g": None,
        "mass_estimation_method": row["mass_estimation_method"],
        "location": row["location"],
        "timestamp": row["timestamp"],
        "cc_by_4_consent": bool(row["cc_by_4_consent"]),
        "review_status": row["review_status"],
        "exif_stripped": bool(row["exif_stripped"]),
        "max_dimension_px": int(row["max_dimension_px"]),
        "parent_image_id": None,
        "item_name": None,
        "bbox": None,
        "ai_confidence": None,
        "notes": row["notes"],
    }
    jsonschema.validate(instance=schema_row, schema=_load_schema())


def test_botswana_packaging_lookup_table_mass_ranges() -> None:
    expected_items = {
        "pet_bottle_330ml",
        "pet_bottle_500ml",
        "pet_bottle_1l",
        "pet_bottle_2l",
        "aluminum_can_330ml",
        "aluminum_can_440ml",
        "hdpe_milk_bottle_2l",
        "chips_packet_small",
        "cardboard_carton_1l",
        "glass_bottle_330ml",
    }
    table = mass_estimation.load_packaging_weights()
    assert expected_items.issubset(table.keys())

    for item in expected_items:
        details = mass_estimation.estimate_mass_details(item_name=item, source="bin_in_situ")
        assert details.method == "lookup_table"
        assert details.mass_min_g is not None and details.mass_max_g is not None
        assert 0 < details.mass_min_g < details.mass_max_g

    m_min, m_max = mass_estimation.estimate_mass_range(item_name="pet_bottle_500ml")
    assert m_min == 15.0 and m_max == 24.0


def test_mirror_volume_fallback_and_source_separation() -> None:
    # Unknown item captured in-situ -> falls back to 45-degree mirror volume range
    details = mass_estimation.estimate_mass_details(
        item_name="unknown_local_container",
        material_class="PET",
        front_bbox=[100, 100, 240, 500],        # 7 cm wide x 20 cm tall at 20 px/cm
        mirror_side_bbox=[550, 105, 690, 495],  # 7 cm deep x 19.5 cm tall at 20 px/cm
        px_per_cm=20.0,
        source="bin_in_situ",
    )
    assert details.method == "mirror_volume"
    assert details.mass_min_g is not None and details.mass_max_g is not None
    assert 0 < details.mass_min_g < details.mass_max_g
    assert details.estimated_volume_cm3 is not None and details.estimated_volume_cm3 > 0

    m_min, m_max = mass_estimation.estimate_mass_range(
        item_name="unknown_local_container",
        material_class="Glass",
        front_bbox=[100, 100, 240, 500],
        mirror_side_bbox=[550, 105, 690, 495],
        px_per_cm=20.0,
        source="bin_in_situ",
    )
    assert m_min is not None and m_max is not None
    assert m_min > details.mass_min_g  # Glass must estimate heavier than PET for same volume

    # Hard constraint: community_upload must NEVER enter mirror volume pipeline
    with pytest.raises(ValueError, match="community_upload"):
        mass_estimation.estimate_mass_range(
            item_name="unknown_local_container",
            material_class="PET",
            front_bbox=[100, 100, 240, 500],
            mirror_side_bbox=[550, 105, 690, 495],
            px_per_cm=20.0,
            source="community_upload",
        )
