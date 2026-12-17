"""Tests for scene-level multi-label autonomous ingestion and Community Verify checklist."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "web_app"))

import app as web_app  # noqa: E402
from pipeline import auto_crop_label, auto_ingest  # noqa: E402
from pipeline.auto_crop_label import Detection  # noqa: E402


def _load_schema() -> dict:
    return json.loads((REPO_ROOT / "data" / "metadata_schema.json").read_text(encoding="utf-8"))


def _make_sharp_scene_bytes(seed: int = 1, size: tuple[int, int] = (640, 480)) -> bytes:
    """Create a crisp high-contrast synthetic waste scene JPEG (high Laplacian variance)."""
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 220, dtype=np.uint8)
    for _ in range(12):
        x1 = int(rng.integers(20, w - 120))
        y1 = int(rng.integers(20, h - 120))
        x2 = x1 + int(rng.integers(40, 110))
        y2 = y1 + int(rng.integers(40, 110))
        color = tuple(int(c) for c in rng.integers(10, 230, size=3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), 2)
    cv2.putText(
        canvas,
        f"ITEM-{seed}",
        (40, h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (10, 10, 200),
        4,
    )
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_blurry_scene_bytes(size: tuple[int, int] = (640, 480)) -> bytes:
    """Create a severely blurred low-contrast image (very low Laplacian variance)."""
    w, h = size
    canvas = np.full((h, w, 3), 150, dtype=np.uint8)
    cv2.circle(canvas, (w // 2, h // 2), 90, (165, 165, 165), -1)
    blurred = cv2.GaussianBlur(canvas, (51, 51), 25.0)
    rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _EmptyDetector:
    """Mock detector returning zero waste detections (triggers waste-presence gate)."""

    def detect(self, image: Image.Image) -> list[Detection]:
        return []


class _HighConfMultiLabelDetector:
    """Mock detector returning multiple high-confidence V1 classes on a cluttered scene."""

    def detect(self, image: Image.Image) -> list[Detection]:
        return [
            Detection("plastic water bottle", "plastic_water_bottle", "PET", [10, 10, 200, 300], 0.93),
            Detection("plastic soda bottle", "plastic_soda_bottle", "PET", [40, 50, 220, 310], 0.87),
            Detection("soda can", "soda_can", "Metal", [250, 80, 400, 260], 0.91),
        ]


class _HighConfSingleClassDetector:
    """Mock detector returning only one V1 class above threshold."""

    def detect(self, image: Image.Image) -> list[Detection]:
        return [
            Detection("glass bottle", "glass_bottle", "Glass", [100, 80, 300, 400], 0.94),
        ]


# ---------------------------------------------------------------------------
# 1. Schema validation for autonomous statuses & multi-label clustered scenes
# ---------------------------------------------------------------------------
def test_schema_accepts_autonomous_and_multilabel_fields() -> None:
    schema = _load_schema()
    base = {
        "image_id": "auto_001",
        "file_name": "auto_001.jpg",
        "source": "community_upload",
        "material_class": "Multi_Class",
        "animal_visit": False,
        "mass_min_g": None,
        "mass_max_g": None,
        "mass_estimation_method": "none",
        "location": "Gaborone",
        "timestamp": "2026-12-17T10:00:00Z",
        "cc_by_4_consent": True,
        "review_status": "auto_approved",
        "exif_stripped": True,
        "max_dimension_px": 1280,
        "image_dhash": "0123456789abcdef",
        "verification_votes": 3,
        "spam_flags": 0,
        "scene_type": "clustered_bin",
        "present_classes": ["PET", "Metal", "Other"],
        "class_confidences": {"PET": 0.93, "Metal": 0.91, "Other": 0.86},
        "notes": "",
    }
    jsonschema.validate(instance=base, schema=schema)

    cv_record = dict(base, review_status="community_verified", scene_type="single_item", material_class="PET", present_classes=["PET"], class_confidences={"PET": 0.95})
    jsonschema.validate(instance=cv_record, schema=schema)

    # Unlabeled must be rejected for auto_approved and community_verified
    for bad_status in ("auto_approved", "community_verified"):
        bad = dict(base, material_class="Unlabeled", review_status=bad_status)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(instance=bad, schema=schema)

    # Invalid class inside present_classes or class_confidences must fail
    bad_present = dict(base, present_classes=["PET", "InvalidClass"])
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_present, schema=schema)


# ---------------------------------------------------------------------------
# 2. Blur rejection gate
# ---------------------------------------------------------------------------
def test_auto_ingest_rejects_blurry_images(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    blur_row = web_app.save_pending_scene(
        raw_bytes=_make_blurry_scene_bytes(),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    summary = auto_ingest.ingest_pending_directory(
        pending_dir=pending_dir,
        approved_dir=approved_dir,
        detector=auto_crop_label.build_detector("dry_run"),
        min_sharpness=35.0,
        dry_run=False,
    )

    assert blur_row["file_name"] in summary["rejected_blur"]
    assert summary["promoted_raw_count"] == 0
    assert summary["auto_approved_count"] == 0
    assert not (pending_dir / "raw_scenes" / blur_row["file_name"]).exists()


# ---------------------------------------------------------------------------
# 3. Duplicate perceptual dHash rejection gate
# ---------------------------------------------------------------------------
def test_auto_ingest_rejects_duplicate_dhash(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    sharp_bytes = _make_sharp_scene_bytes(seed=42)
    row_first = web_app.save_pending_scene(
        raw_bytes=sharp_bytes,
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )
    row_dup = web_app.save_pending_scene(
        raw_bytes=sharp_bytes,
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    summary = auto_ingest.ingest_pending_directory(
        pending_dir=pending_dir,
        approved_dir=approved_dir,
        detector=None,
        min_sharpness=35.0,
        dry_run=False,
    )

    assert summary["promoted_raw_count"] == 1
    assert len(summary["rejected_duplicate"]) == 1
    assert row_dup["file_name"] in summary["rejected_duplicate"]
    assert (approved_dir / "raw_images" / row_first["file_name"]).exists()
    assert not (approved_dir / "raw_images" / row_dup["file_name"]).exists()


# ---------------------------------------------------------------------------
# 4. Empty-waste quarantine & multi-label scene auto-approval / borderline routing
# ---------------------------------------------------------------------------
def test_auto_ingest_quarantines_empty_waste_scene(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    row = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=15),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    summary = auto_ingest.ingest_pending_directory(
        pending_dir=pending_dir,
        approved_dir=approved_dir,
        detector=_EmptyDetector(),
        min_sharpness=35.0,
        dry_run=False,
    )

    assert row["file_name"] in summary["rejected_no_waste"]
    assert summary["auto_approved_count"] == 0
    assert summary["promoted_raw_count"] == 0
    assert not (approved_dir / "images" / row["file_name"]).exists()
    # Remains quarantined in pending_review/
    pending_df = web_app.load_metadata_df(pending_dir / "metadata.csv")
    assert len(pending_df) == 1
    assert pending_df.loc[0, "material_class"] == "Unlabeled"


def test_auto_ingest_multilabel_tagging_and_auto_approval_routing(tmp_path: Path) -> None:
    # A) High-confidence multi-class scene -> full scene auto_approved WITHOUT cropping
    pending_a = tmp_path / "pending_a"
    approved_a = tmp_path / "approved_a"
    scene_multi = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=7),
        location="Francistown",
        cc_by_4_consent=True,
        pending_dir=pending_a,
    )

    res_a = auto_ingest.ingest_pending_directory(
        pending_dir=pending_a,
        approved_dir=approved_a,
        detector=_HighConfMultiLabelDetector(),
        min_sharpness=35.0,
        auto_approve_conf=0.85,
        dry_run=False,
    )
    assert res_a["auto_approved_count"] == 1
    assert res_a["borderline_count"] == 0
    assert (approved_a / "images" / scene_multi["file_name"]).exists()
    # Full scene promoted (original 640x480 preserved, NOT cropped)
    with Image.open(approved_a / "images" / scene_multi["file_name"]) as promoted_img:
        assert promoted_img.size == (640, 480)

    adf = web_app.load_metadata_df(approved_a / "metadata.csv")
    assert len(adf) == 1
    assert adf.loc[0, "review_status"] == "auto_approved"
    assert adf.loc[0, "scene_type"] == "clustered_bin"
    assert adf.loc[0, "material_class"] == "Multi_Class"
    assert adf.loc[0, "source"] == "community_upload"
    assert json.loads(adf.loc[0, "present_classes"]) == ["PET", "Metal"]
    assert json.loads(adf.loc[0, "class_confidences"]) == {"PET": 0.93, "Metal": 0.91}

    # B) High-confidence single-class scene -> material_class set to that single class
    pending_b = tmp_path / "pending_b"
    approved_b = tmp_path / "approved_b"
    web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=8),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_b,
    )
    res_b = auto_ingest.ingest_pending_directory(
        pending_dir=pending_b,
        approved_dir=approved_b,
        detector=_HighConfSingleClassDetector(),
        min_sharpness=35.0,
        auto_approve_conf=0.85,
        dry_run=False,
    )
    assert res_b["auto_approved_count"] == 1
    bdf = web_app.load_metadata_df(approved_b / "metadata.csv")
    assert bdf.loc[0, "material_class"] == "Glass"
    assert json.loads(bdf.loc[0, "present_classes"]) == ["Glass"]
    assert bdf.loc[0, "scene_type"] == "clustered_bin"

    # C) Borderline multi-label scene (DryRunDetector: PET=0.88, Other=0.76 < 0.85) ->
    #    stays in staging with AI-suggested present_classes for Community Verify
    pending_c = tmp_path / "pending_c"
    approved_c = tmp_path / "approved_c"
    scene_border = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=9),
        location="Maun",
        cc_by_4_consent=True,
        pending_dir=pending_c,
    )
    res_c = auto_ingest.ingest_pending_directory(
        pending_dir=pending_c,
        approved_dir=approved_c,
        detector=auto_crop_label.build_detector("dry_run"),
        min_sharpness=35.0,
        auto_approve_conf=0.85,
        dry_run=False,
    )
    assert res_c["auto_approved_count"] == 0
    assert res_c["borderline_count"] == 1
    assert (pending_c / "raw_scenes" / scene_border["file_name"]).exists()

    cdf = web_app.load_metadata_df(pending_c / "metadata.csv")
    assert len(cdf) == 1
    assert cdf.loc[0, "review_status"] == "pending_review"
    assert cdf.loc[0, "material_class"] == "Multi_Class"
    assert json.loads(cdf.loc[0, "present_classes"]) == ["PET", "Other"]
    assert json.loads(cdf.loc[0, "class_confidences"]) == {"PET": 0.88, "Other": 0.76}

    # Remote ingest gracefully skips when secrets are missing
    remote_res = auto_ingest.run_remote_ingest(
        hf_token="",
        hf_dataset_repo="",
        hf_staging_repo="",
    )
    assert remote_res["skipped_missing_secrets"] is True
    assert set(remote_res["missing_secrets"]) == {"HF_TOKEN", "HF_DATASET_REPO", "HF_STAGING_REPO"}


# ---------------------------------------------------------------------------
# 5. Community Verify: 3-vote checklist promotion, category explosion & 2-flag spam
# ---------------------------------------------------------------------------
def test_community_verify_three_vote_checklist_promotion_and_stats_explosion(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    scene_row = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=99),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )
    image_id = scene_row["image_id"]

    # Empty checklist is blocked
    empty_vote = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm_checklist",
        selected_classes=[],
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert empty_vote["ok"] is False

    # Visitor 1 ticks PET + Metal + Paper_Cardboard -> saved as vote 1/3
    v1 = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm_checklist",
        selected_classes=["Metal", "PET", "Paper_Cardboard"],
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert v1["ok"] is True
    assert v1["promoted"] is False
    assert v1["verification_votes"] == 1
    assert v1["material_class"] == "Multi_Class"
    assert v1["present_classes"] == ["PET", "Metal", "Paper_Cardboard"]

    # Visitor 2 confirms the exact same checklist -> vote 2/3
    v2 = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm_checklist",
        selected_classes=["PET", "Metal", "Paper_Cardboard"],
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert v2["ok"] is True
    assert v2["promoted"] is False
    assert v2["verification_votes"] == 2

    # Visitor 3 confirms the same checklist -> vote 3/3 -> auto-promoted as community_verified!
    v3 = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm_checklist",
        selected_classes=["Paper_Cardboard", "PET", "Metal"],  # order-insensitive
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert v3["ok"] is True
    assert v3["promoted"] is True
    assert v3["review_status"] == "community_verified"
    assert v3["verification_votes"] == 3

    approved_df = web_app.load_metadata_df(approved_dir / "metadata.csv")
    assert len(approved_df) == 1
    assert approved_df.loc[0, "review_status"] == "community_verified"
    assert approved_df.loc[0, "material_class"] == "Multi_Class"
    assert json.loads(approved_df.loc[0, "present_classes"]) == ["PET", "Metal", "Paper_Cardboard"]
    assert (approved_dir / "images" / scene_row["file_name"]).exists()
    assert web_app.load_metadata_df(pending_dir / "metadata.csv").empty

    # Verify Dataset Stats category counter explodes multi-label present_classes + single-item rows
    extra_single = pd.DataFrame(
        [{"material_class": "PET", "present_classes": "", "source": "bin_in_situ"}]
    )
    combined = pd.concat([approved_df, extra_single], ignore_index=True)
    counts = web_app.compute_category_counts(combined)
    assert counts["PET"] == 2
    assert counts["Metal"] == 1
    assert counts["Paper_Cardboard"] == 1
    assert counts["Glass"] == 0


def test_community_verify_two_spam_flags_hides_item(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    row = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=123),
        location="Maun",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )
    image_id = row["image_id"]

    # 1st spam flag: still visible in Community Verify
    f1 = web_app.cast_community_vote(
        image_id=image_id,
        action="spam",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert f1["ok"] is True
    assert f1["spam_flags"] == 1
    assert f1["hidden_spam"] is False
    df_after_1 = web_app.get_community_verifiable_df(web_app.load_metadata_df(pending_dir / "metadata.csv"))
    assert len(df_after_1) == 1

    # 2nd spam flag: hidden from Community Verify
    f2 = web_app.cast_community_vote(
        image_id=image_id,
        action="spam",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert f2["ok"] is True
    assert f2["spam_flags"] == 2
    assert f2["hidden_spam"] is True
    df_after_2 = web_app.get_community_verifiable_df(web_app.load_metadata_df(pending_dir / "metadata.csv"))
    assert df_after_2.empty
