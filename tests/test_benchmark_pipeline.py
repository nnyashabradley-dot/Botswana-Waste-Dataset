"""Tests for Milestone 2: zero_shot_label.py and train_compare.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from capture_app import motion_capture  # noqa: E402
from pipeline import train_compare, zero_shot_label  # noqa: E402
from pipeline.auto_crop_label import build_detector, load_metadata_df  # noqa: E402


def test_strict_in_situ_vs_community_upload_split_isolation() -> None:
    rows = []
    for cls in train_compare.V1_CLASSES:
        for i in range(6):
            rows.append(
                {
                    "image_id": f"bin_{cls}_{i}",
                    "file_name": f"bin_{cls}_{i}.jpg",
                    "source": "bin_in_situ",
                    "material_class": cls,
                }
            )
        for j in range(4):
            rows.append(
                {
                    "image_id": f"com_{cls}_{j}",
                    "file_name": f"com_{cls}_{j}.jpg",
                    "source": "community_upload",
                    "material_class": cls,
                }
            )
    df = pd.DataFrame(rows)

    train_df, test_df, excluded_community = train_compare.split_in_situ_benchmark(
        df, test_ratio=0.30, seed=7
    )
    assert excluded_community == 4 * len(train_compare.V1_CLASSES)
    assert set(test_df["source"]) == {"bin_in_situ"}
    assert set(train_df["source"]) == {"bin_in_situ"}
    assert set(train_df["image_id"]).isdisjoint(set(test_df["image_id"]))

    # Even if community uploads are allowed in train, held-out test must remain 100% bin_in_situ
    train_aug, test_aug, _ = train_compare.split_in_situ_benchmark(
        df, test_ratio=0.30, seed=7, allow_community_in_train=True
    )
    assert "community_upload" in set(train_aug["source"])
    assert set(test_aug["source"]) == {"bin_in_situ"}

    # Fails cleanly if only community_upload rows exist
    only_community = df[df["source"] == "community_upload"]
    with pytest.raises(ValueError, match="bin_in_situ"):
        train_compare.split_in_situ_benchmark(only_community)


def test_zero_shot_label_dry_run_confidence_routing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    pending_dir = tmp_path / "pending_review"

    # 1. Create a real synthetic bin_in_situ capture
    motion_capture.run_synthetic_test(output_dir=raw_dir, location="Gaborone - Pilot Bin 01")

    # 2. Also inject a community_upload image + row to verify it is strictly skipped
    comm_img = raw_dir / "community_should_skip.jpg"
    Image.new("RGB", (300, 300), color=(100, 100, 100)).save(comm_img, format="JPEG")
    cap_csv = raw_dir / "bin_captures.csv"
    cap_df = pd.read_csv(cap_csv, dtype=str, keep_default_na=False)
    extra = cap_df.iloc[0].to_dict()
    extra["image_id"] = "comm_skip_01"
    extra["file_name"] = comm_img.name
    extra["source"] = "community_upload"
    pd.concat([cap_df, pd.DataFrame([extra])], ignore_index=True).to_csv(cap_csv, index=False)

    # DryRunDetector returns 0.88 (PET) and 0.76 (Other); at threshold 0.80,
    # 1 detection goes to auto_labeled_candidates.csv and 1 goes to pending_review/
    summary = zero_shot_label.prelabel_in_situ_images(
        raw_dir=raw_dir,
        pending_dir=pending_dir,
        detector=build_detector("dry_run"),
        conf_threshold=0.80,
    )
    assert summary["images_scanned"] == 2
    assert summary["images_processed"] == 1
    assert summary["skipped_non_in_situ"] == 1
    assert summary["high_confidence_count"] == 1
    assert summary["low_confidence_routed"] == 1

    cand_df = load_metadata_df(raw_dir / "auto_labeled_candidates.csv")
    assert len(cand_df) == 1
    assert cand_df.loc[0, "source"] == "bin_in_situ"
    assert cand_df.loc[0, "material_class"] == "PET"
    assert float(cand_df.loc[0, "ai_confidence"]) >= 0.80

    pend_df = load_metadata_df(pending_dir / "metadata.csv")
    assert len(pend_df) == 1
    assert pend_df.loc[0, "source"] == "bin_in_situ"
    assert pend_df.loc[0, "material_class"] == "Other"
    assert float(pend_df.loc[0, "ai_confidence"]) < 0.80
    assert (pending_dir / "images" / pend_df.loc[0, "file_name"]).exists()


def test_train_compare_synthetic_smoke_test(tmp_path: Path) -> None:
    report_path = tmp_path / "benchmark_report.md"
    res = train_compare.run_synthetic_smoke_test(report_path=report_path, seed=42)

    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "Local vs. Imported Benchmark Report" in report_text
    assert "`community_upload` Rows Excluded from Test Split" in report_text

    assert res["test_sources"] == {"bin_in_situ"}
    assert res["excluded_community"] == 2 * len(train_compare.V1_CLASSES)
    assert res["local"].accuracy > res["baseline"].accuracy
    assert res["local"].accuracy >= 0.85
