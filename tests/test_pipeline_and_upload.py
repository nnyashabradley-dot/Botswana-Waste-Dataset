"""Tests for metadata schema, simplified upload flow, admin review guard, and auto_crop_label."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "web_app"))

import app as web_app  # noqa: E402
from pipeline import auto_crop_label, build_hf_dataset_card, upload_raw_images  # noqa: E402


def _make_jpeg_with_exif(size: tuple[int, int] = (2000, 1200)) -> bytes:
    """Create an in-memory JPEG containing dummy EXIF metadata."""
    img = Image.new("RGB", size, color=(60, 140, 210))
    exif = Image.Exif()
    exif[271] = "TestCamera"
    exif[272] = "PhonePro"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _load_schema() -> dict:
    return json.loads((REPO_ROOT / "data" / "metadata_schema.json").read_text(encoding="utf-8"))


def _base_record(**overrides) -> dict:
    record = {
        "image_id": "scene_20261216T120000Z_abc12345",
        "file_name": "scene_20261216T120000Z_abc12345.jpg",
        "source": "community_upload",
        "material_class": "Unlabeled",
        "animal_visit": False,
        "mass_min_g": None,
        "mass_max_g": None,
        "mass_estimation_method": "none",
        "location": "Gaborone",
        "timestamp": "2026-12-16T12:00:00Z",
        "cc_by_4_consent": True,
        "review_status": "pending_review",
        "exif_stripped": True,
        "max_dimension_px": 1280,
        "parent_image_id": None,
        "item_name": None,
        "bbox": None,
        "ai_confidence": None,
        "notes": "",
    }
    record.update(overrides)
    return record


# ---------------------------------------------------------------------------
# 1. Schema validation tests
# ---------------------------------------------------------------------------
def test_schema_allows_unlabeled_only_in_pending_review() -> None:
    schema = _load_schema()

    pending_unlabeled = _base_record(material_class="Unlabeled", review_status="pending_review")
    jsonschema.validate(instance=pending_unlabeled, schema=schema)

    approved_unlabeled = _base_record(material_class="Unlabeled", review_status="approved")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=approved_unlabeled, schema=schema)


def test_schema_validates_ai_crop_fields() -> None:
    schema = _load_schema()

    crop_record = _base_record(
        image_id="scene_001_crop01_abcdef",
        file_name="scene_001_crop01_abcdef.jpg",
        material_class="Other",
        review_status="approved",
        parent_image_id="scene_001",
        item_name="chips_packet",
        bbox=[12.0, 24.5, 410.0, 520.0],
        ai_confidence=0.87,
    )
    jsonschema.validate(instance=crop_record, schema=schema)

    bad_bbox = dict(crop_record, bbox=[10.0, 20.0, 30.0])
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_bbox, schema=schema)

    bad_conf = dict(crop_record, ai_confidence=1.25)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=bad_conf, schema=schema)


# ---------------------------------------------------------------------------
# 2. Simplified multi-photo upload & Admin Review guard tests
# ---------------------------------------------------------------------------
def test_simplified_multi_upload_scrubs_and_saves_to_raw_scenes(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    raw_bytes = _make_jpeg_with_exif((2400, 1600))
    assert len(Image.open(io.BytesIO(raw_bytes)).getexif()) >= 2

    # Consent must be required
    with pytest.raises(ValueError):
        web_app.save_pending_scenes_batch(
            [raw_bytes],
            location="Gaborone",
            cc_by_4_consent=False,
            pending_dir=pending_dir,
        )

    rows = web_app.save_pending_scenes_batch(
        [raw_bytes, raw_bytes],
        location="Gaborone - Main Mall",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    assert len(rows) == 2
    for row in rows:
        saved_path = pending_dir / "raw_scenes" / row["file_name"]
        assert saved_path.exists()
        assert row["source"] == "community_upload"
        assert row["material_class"] == "Unlabeled"
        assert row["review_status"] == "pending_review"
        assert row["location"] == "Gaborone - Main Mall"

        with Image.open(saved_path) as saved_img:
            assert saved_img.mode == "RGB"
            assert max(saved_img.size) == 1280
            assert len(saved_img.getexif()) == 0

    df = web_app.load_metadata_df(pending_dir / "metadata.csv")
    assert len(df) == 2
    assert set(df["material_class"]) == {"Unlabeled"}


def test_admin_review_blocks_unlabeled_and_approves_labeled_scene(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"
    raw_bytes = _make_jpeg_with_exif((800, 600))

    row = web_app.save_pending_scene(
        raw_bytes=raw_bytes,
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # Approving while still Unlabeled must be blocked
    ok, msg = web_app.approve_pending_item(
        image_id=row["image_id"],
        updated_material_class="Unlabeled",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert not ok
    assert "Unlabeled" in msg
    assert (pending_dir / "raw_scenes" / row["file_name"]).exists()

    # Approving after selecting a V1 class succeeds
    ok2, msg2 = web_app.approve_pending_item(
        image_id=row["image_id"],
        updated_material_class="PET",
        updated_item_name="water_bottle",
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert ok2
    assert "Local mode" in msg2
    assert not (pending_dir / "raw_scenes" / row["file_name"]).exists()
    assert (approved_dir / "images" / row["file_name"]).exists()

    approved_df = web_app.load_metadata_df(approved_dir / "metadata.csv")
    assert len(approved_df) == 1
    assert approved_df.loc[0, "material_class"] == "PET"
    assert approved_df.loc[0, "item_name"] == "water_bottle"
    assert approved_df.loc[0, "review_status"] == "approved"


# ---------------------------------------------------------------------------
# 3. auto_crop_label.py dry-run pipeline tests
# ---------------------------------------------------------------------------
def test_auto_crop_label_dry_run_creates_schema_valid_crops_and_approves(tmp_path: Path) -> None:
    schema = _load_schema()
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    scene_row = web_app.save_pending_scene(
        raw_bytes=_make_jpeg_with_exif((1000, 800)),
        location="Francistown",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # First run: processes raw scene and produces 2 mock crops
    summary = auto_crop_label.process_raw_scenes(
        pending_dir=pending_dir,
        detector=auto_crop_label.build_detector("dry_run"),
    )
    assert summary["scenes_found"] == 1
    assert summary["scenes_processed"] == 1
    assert summary["scenes_skipped"] == 0
    assert summary["crops_created"] == 2

    # Second run without reprocess=True: skips already-cropped scene
    summary2 = auto_crop_label.process_raw_scenes(
        pending_dir=pending_dir,
        detector=auto_crop_label.build_detector("dry_run"),
    )
    assert summary2["scenes_processed"] == 0
    assert summary2["scenes_skipped"] == 1
    assert summary2["crops_created"] == 0

    df = web_app.load_metadata_df(pending_dir / "metadata.csv")
    crops_df = df[df["parent_image_id"] == scene_row["image_id"]].reset_index(drop=True)
    assert len(crops_df) == 2

    for _, crop in crops_df.iterrows():
        crop_path = pending_dir / "images" / crop["file_name"]
        assert crop_path.exists()
        assert crop["source"] == "community_upload"
        assert crop["location"] == "Francistown"
        assert crop["material_class"] in web_app.V1_CLASSES
        assert crop["item_name"] in {"plastic_water_bottle", "chips_packet"}

        parsed_bbox = json.loads(crop["bbox"])
        conf = float(crop["ai_confidence"])
        assert len(parsed_bbox) == 4
        assert 0.0 <= conf <= 1.0

        # Validate against data/metadata_schema.json
        schema_instance = {
            "image_id": crop["image_id"],
            "file_name": crop["file_name"],
            "source": crop["source"],
            "material_class": crop["material_class"],
            "animal_visit": crop["animal_visit"].lower() == "true",
            "mass_min_g": None,
            "mass_max_g": None,
            "mass_estimation_method": crop["mass_estimation_method"],
            "location": crop["location"],
            "timestamp": crop["timestamp"],
            "cc_by_4_consent": crop["cc_by_4_consent"].lower() == "true",
            "review_status": crop["review_status"],
            "exif_stripped": crop["exif_stripped"].lower() == "true",
            "max_dimension_px": int(crop["max_dimension_px"]),
            "parent_image_id": crop["parent_image_id"],
            "item_name": crop["item_name"],
            "bbox": parsed_bbox,
            "ai_confidence": conf,
            "notes": crop["notes"],
        }
        jsonschema.validate(instance=schema_instance, schema=schema)

    # Admin can approve an AI-cropped item directly (already has V1 material_class)
    first_crop_id = crops_df.loc[0, "image_id"]
    first_crop_class = crops_df.loc[0, "material_class"]
    ok, _ = web_app.approve_pending_item(
        image_id=first_crop_id,
        updated_material_class=first_crop_class,
        pending_dir=pending_dir,
        approved_dir=approved_dir,
    )
    assert ok
    assert (approved_dir / "images" / crops_df.loc[0, "file_name"]).exists()

    # Admin can reject the second AI-cropped item
    second_crop_id = crops_df.loc[1, "image_id"]
    ok_rej, _ = web_app.reject_pending_item(second_crop_id, pending_dir=pending_dir)
    assert ok_rej
    assert not (pending_dir / "images" / crops_df.loc[1, "file_name"]).exists()


# ---------------------------------------------------------------------------
# 4. Raw scene upload to HF raw_images/ tests
# ---------------------------------------------------------------------------
def test_upload_raw_images_dry_run_and_missing_config(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    rows = web_app.save_pending_scenes_batch(
        [_make_jpeg_with_exif((900, 700)), _make_jpeg_with_exif((800, 600))],
        location="Maun",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # Dry-run succeeds even without HF_TOKEN
    dry_result = upload_raw_images.upload_raw_scenes(
        pending_dir=pending_dir,
        hf_token="",
        hf_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
        dry_run=True,
    )
    assert dry_result["dry_run"] is True
    assert dry_result["uploaded"] is False
    assert len(dry_result["files"]) == 2
    df = dry_result["metadata_df"]
    assert set(df["material_class"]) == {"Unlabeled"}
    assert set(df["source"]) == {"community_upload"}
    assert set(df["location"]) == {"Maun"}
    assert set(df["cc_by_4_consent"]) == {"True"}
    assert set(df["file_name"]) == {r["file_name"] for r in rows}

    # Live upload without HF_TOKEN raises clear MissingConfigError
    with pytest.raises(upload_raw_images.MissingConfigError):
        upload_raw_images.upload_raw_scenes(
            pending_dir=pending_dir,
            hf_token="",
            hf_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
            dry_run=False,
        )


def test_upload_raw_images_folder_and_admin_raw_button(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    approved_dir = tmp_path / "approved"

    row1 = web_app.save_pending_scene(
        raw_bytes=_make_jpeg_with_exif((640, 480)),
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )
    row2 = web_app.save_pending_scene(
        raw_bytes=_make_jpeg_with_exif((640, 480)),
        location="Kasane",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # 1. Batch upload_folder call via fake HfApi
    folder_calls: list[dict] = []

    class FakeFolderApi:
        def upload_folder(self, **kwargs):
            staged_files = sorted(p.name for p in Path(kwargs["folder_path"]).iterdir())
            folder_calls.append({"kwargs": kwargs, "staged_files": staged_files})

    res = upload_raw_images.upload_raw_scenes(
        pending_dir=pending_dir,
        hf_token="dummy_token_for_unit_test",
        hf_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
        dry_run=False,
        api=FakeFolderApi(),  # type: ignore[arg-type]
    )
    assert res["uploaded"] is True
    assert len(folder_calls) == 1
    assert folder_calls[0]["kwargs"]["path_in_repo"] == "raw_images"
    assert folder_calls[0]["kwargs"]["repo_type"] == "dataset"
    assert "metadata.csv" in folder_calls[0]["staged_files"]
    assert row1["file_name"] in folder_calls[0]["staged_files"]

    # 2. Admin Review "Upload to HF raw_images/" button helper (with fake HfApi)
    file_calls: list[dict] = []

    class FakeFileApi:
        def upload_file(self, **kwargs):
            file_calls.append(kwargs)

    ok, msg = web_app.upload_raw_scene_to_hf_raw_images(
        image_id=row2["image_id"],
        pending_dir=pending_dir,
        approved_dir=approved_dir,
        hf_token="dummy_token_for_unit_test",
        hf_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
        api=FakeFileApi(),  # type: ignore[arg-type]
    )
    assert ok
    assert "raw_images/" in msg
    assert not (pending_dir / "raw_scenes" / row2["file_name"]).exists()
    assert (approved_dir / "raw_images" / row2["file_name"]).exists()
    # Clean labeled approved/metadata.csv must remain untouched
    assert not (approved_dir / "metadata.csv").exists()
    raw_df = web_app._load_raw_metadata_df(approved_dir / "raw_images" / "metadata.csv")
    assert len(raw_df) == 1
    assert raw_df.loc[0, "material_class"] == "Unlabeled"
    assert raw_df.loc[0, "location"] == "Kasane"
    assert [c["path_in_repo"] for c in file_calls] == [
        f"raw_images/{row2['file_name']}",
        "raw_images/metadata.csv",
    ]


# ---------------------------------------------------------------------------
# 5. Milestone 3: Cloud HF_STAGING_REPO & HF Dataset Card tests
# ---------------------------------------------------------------------------
def test_cloud_staging_mirror_and_public_repo_guard(tmp_path: Path) -> None:
    pending_dir = tmp_path / "pending_review"
    rows = web_app.save_pending_scenes_batch(
        [_make_jpeg_with_exif((640, 480))],
        location="Gaborone",
        cc_by_4_consent=True,
        pending_dir=pending_dir,
    )

    # Local-only fallback when HF_STAGING_REPO is unset
    mirrored, msg = web_app.mirror_pending_scenes_to_staging(
        saved_rows=rows,
        pending_dir=pending_dir,
        hf_token="",
        hf_staging_repo="",
    )
    assert mirrored is False
    assert "Local-only" in msg

    # Strictly refuses to mirror unreviewed uploads to the public dataset repo
    with pytest.raises(ValueError, match="public dataset repo"):
        web_app.mirror_pending_scenes_to_staging(
            saved_rows=rows,
            pending_dir=pending_dir,
            hf_token="dummy_token",
            hf_staging_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
            hf_public_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
        )

    # Mirrors cleanly to a separate private staging repo
    calls: list[dict] = []

    class FakeStagingApi:
        def upload_file(self, **kwargs):
            calls.append(kwargs)

    ok, ok_msg = web_app.mirror_pending_scenes_to_staging(
        saved_rows=rows,
        pending_dir=pending_dir,
        hf_token="dummy_token",
        hf_staging_repo="Nyasha7ngorima/botswana-waste-private-staging",
        hf_public_repo="Nyasha7ngorima/Botswana-Waste-Dataset",
        api=FakeStagingApi(),  # type: ignore[arg-type]
    )
    assert ok is True
    assert "private staging repo" in ok_msg
    assert [c["path_in_repo"] for c in calls] == [
        f"pending_review/raw_scenes/{rows[0]['file_name']}",
        "pending_review/metadata.csv",
    ]


def test_build_hf_dataset_card_generates_valid_card(tmp_path: Path) -> None:
    out_card = tmp_path / "HF_DATASET_CARD.md"
    written = build_hf_dataset_card.write_dataset_card(output_path=out_card)
    assert written == out_card and out_card.exists()

    text = out_card.read_text(encoding="utf-8")
    assert text.startswith("---\nlicense: cc-by-4.0\n")
    assert "Nyasha7ngorima/Botswana-Waste-Dataset" in text
    assert "`bin_in_situ`" in text and "`community_upload`" in text
    assert "`mass_min_g`" in text and "`mass_max_g`" in text
    assert "`pet_bottle_500ml`" in text
    assert "EXIF" in text


