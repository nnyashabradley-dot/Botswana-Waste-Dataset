"""Tests for autonomous ingestion (auto_ingest.py) and Community Verify workflow."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "web_app"))

import app as web_app  # noqa: E402
from pipeline import auto_crop_label, auto_ingest  # noqa: E402


def _load_schema() -> dict:
    return json.loads((REPO_ROOT / "data" / "metadata_schema.json").read_text(encoding="utf-8"))


def _make_sharp_scene_bytes(seed: int = 1, size: tuple[int, int] = (640, 480)) -> bytes:
    """Create a crisp high-contrast synthetic waste scene JPEG (high Laplacian variance)."""
    w, h = size
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 220, dtype=np.uint8)
    # Draw crisp geometric shapes & text unique per seed so dHash is distinct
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


# ---------------------------------------------------------------------------
# 1. Schema validation for new statuses & autonomous fields
# ---------------------------------------------------------------------------
def test_schema_accepts_autonomous_statuses_and_fields() -> None:
    schema = _load_schema()
    base = {
        "image_id": "auto_001",
        "file_name": "auto_001.jpg",
        "source": "community_upload",
        "material_class": "PET",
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
        "notes": "",
    }
    jsonschema.validate(instance=base, schema=schema)

    cv_record = dict(base, review_status="community_verified", verification_votes=3)
    jsonschema.validate(instance=cv_record, schema=schema)

    # Unlabeled must be rejected for auto_approved and community_verified
    for bad_status in ("auto_approved", "community_verified"):
        bad = dict(base, material_class="Unlabeled", review_status=bad_status)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(instance=bad, schema=schema)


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
# 4. Auto-approval threshold routing & strict source separation
# ---------------------------------------------------------------------------
def test_auto_ingest_auto_approval_and_borderline_routing(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    scene_row = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=7),
        location="Francistown",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # DryRunDetector outputs 0.88 (PET) and 0.76 (Other).
    # With auto_approve_conf=0.85:
    #   - Clean scene -> approved/raw_images/
    #   - 0.88 PET crop -> approved/images/ with review_status='auto_approved'
    #   - 0.76 Other crop -> remains in pending_review/images/ for Community Verify
    summary = auto_ingest.ingest_pending_directory(
        pending_dir=pending_dir,
        approved_dir=approved_dir,
        detector=auto_crop_label.build_detector("dry_run"),
        min_sharpness=35.0,
        auto_approve_conf=0.85,
        dry_run=False,
    )

    assert summary["promoted_raw_count"] == 1
    assert summary["auto_approved_count"] == 1
    assert summary["borderline_count"] == 1

    assert (approved_dir / "raw_images" / scene_row["file_name"]).exists()

    approved_df = web_app.load_metadata_df(approved_dir / "metadata.csv")
    assert len(approved_df) == 1
    assert approved_df.loc[0, "review_status"] == "auto_approved"
    assert approved_df.loc[0, "material_class"] == "PET"
    assert approved_df.loc[0, "source"] == "community_upload"  # strict separation preserved
    assert len(approved_df.loc[0, "image_dhash"]) == 16
    assert (approved_dir / "images" / approved_df.loc[0, "file_name"]).exists()

    pending_df = web_app.load_metadata_df(pending_dir / "metadata.csv")
    assert len(pending_df) == 1
    assert pending_df.loc[0, "review_status"] == "pending_review"
    assert pending_df.loc[0, "material_class"] == "Other"
    assert pending_df.loc[0, "source"] == "community_upload"
    assert (pending_dir / "images" / pending_df.loc[0, "file_name"]).exists()

    # Remote ingest gracefully skips when secrets are missing
    remote_res = auto_ingest.run_remote_ingest(
        hf_token="",
        hf_dataset_repo="",
        hf_staging_repo="",
    )
    assert remote_res["skipped_missing_secrets"] is True
    assert set(remote_res["missing_secrets"]) == {"HF_TOKEN", "HF_DATASET_REPO", "HF_STAGING_REPO"}


# ---------------------------------------------------------------------------
# 5. Community Verify: 3-vote automatic promotion & 2-flag spam hiding
# ---------------------------------------------------------------------------
def test_community_verify_three_vote_promotion_and_suggest(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    scene_row = web_app.save_pending_scene(
        raw_bytes=_make_sharp_scene_bytes(seed=99),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )
    image_id = scene_row["image_id"]

    # Confirming an Unlabeled item is blocked until a V1 class is suggested
    blocked = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert blocked["ok"] is False

    # Visitor 1 suggests Metal -> sets class='Metal' and verification_votes=1
    v1 = web_app.cast_community_vote(
        image_id=image_id,
        action="suggest",
        suggested_class="Metal",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert v1["ok"] is True
    assert v1["promoted"] is False
    assert v1["verification_votes"] == 1

    # Visitor 2 confirms -> verification_votes=2 (still pending)
    v2 = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert v2["ok"] is True
    assert v2["promoted"] is False
    assert v2["verification_votes"] == 2

    # Visitor 3 confirms -> verification_votes=3 -> auto-promoted as community_verified!
    v3 = web_app.cast_community_vote(
        image_id=image_id,
        action="confirm",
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
    assert approved_df.loc[0, "material_class"] == "Metal"
    assert approved_df.loc[0, "verification_votes"] == "3"
    assert (approved_dir / "images" / scene_row["file_name"]).exists()

    pending_df = web_app.load_metadata_df(pending_dir / "metadata.csv")
    assert pending_df.empty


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
