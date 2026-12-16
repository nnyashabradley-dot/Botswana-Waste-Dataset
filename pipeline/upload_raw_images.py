"""Upload scrubbed raw scenes from pending_review/raw_scenes/ to HF raw_images/.

Keeps uncropped/unlabeled raw scenes cleanly separated under ``raw_images/``
and ``raw_images/metadata.csv`` in the Hugging Face dataset repository so they
never mix with the clean labeled root ``metadata.csv``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PENDING_DIR = REPO_ROOT / "pending_review"
DEFAULT_RAW_SCENES_SUBDIR = "raw_scenes"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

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
    "notes",
]

PLACEHOLDER_SECRETS = {
    "",
    "your_huggingface_token_here",
    "change_me_strong_password",
    "your_username/botswana-waste-dataset",
}


class MissingConfigError(RuntimeError):
    """Raised when required Hugging Face environment variables are not configured."""


def is_configured(value: str | None) -> bool:
    """Return True if an env value is set and not an example placeholder."""
    return bool(value and value.strip() and value.strip() not in PLACEHOLDER_SECRETS)


def load_hf_config(env_path: Path | None = None) -> tuple[str, str]:
    """Load HF_TOKEN and HF_DATASET_REPO from .env / environment variables."""
    load_dotenv(env_path or (REPO_ROOT / ".env"), override=False)
    token = os.getenv("HF_TOKEN", "").strip()
    repo_id = os.getenv("HF_DATASET_REPO", "").strip()
    return token, repo_id


def load_csv_safely(csv_path: Path) -> pd.DataFrame:
    """Load a metadata CSV as strings, returning an empty DataFrame if absent."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=RAW_METADATA_COLUMNS)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in RAW_METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[RAW_METADATA_COLUMNS].copy()


def fetch_remote_raw_metadata(repo_id: str, token: str) -> pd.DataFrame | None:
    """Fetch existing raw_images/metadata.csv from Hugging Face if present."""
    try:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename="raw_images/metadata.csv",
            repo_type="dataset",
            token=token,
        )
        return load_csv_safely(Path(local_path))
    except Exception:
        return None


def merge_raw_metadata(
    existing_df: pd.DataFrame | None,
    new_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Merge new raw scene rows into existing raw_images/metadata.csv without duplicates."""
    base = (
        existing_df.reindex(columns=RAW_METADATA_COLUMNS, fill_value="").copy()
        if existing_df is not None and not existing_df.empty
        else pd.DataFrame(columns=RAW_METADATA_COLUMNS)
    )
    if not new_rows:
        return base

    new_df = pd.DataFrame(
        [
            {
                col: ("" if row.get(col) is None else str(row.get(col)))
                for col in RAW_METADATA_COLUMNS
            }
            for row in new_rows
        ],
        columns=RAW_METADATA_COLUMNS,
    )

    combined = pd.concat([base, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["file_name"], keep="last").reset_index(drop=True)
    return combined[RAW_METADATA_COLUMNS]


def build_raw_scene_rows(
    raw_scenes_dir: Path,
    pending_metadata_csv: Path,
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Collect scrubbed raw scene images and build Unlabeled raw_images metadata rows."""
    if not raw_scenes_dir.exists():
        return [], []

    image_paths = sorted(
        p for p in raw_scenes_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        return [], []

    pending_df = load_csv_safely(pending_metadata_csv)
    by_filename = {
        str(r["file_name"]).strip(): r.to_dict()
        for _, r in pending_df.iterrows()
        if str(r["file_name"]).strip()
    }

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: list[dict[str, Any]] = []
    for img_path in image_paths:
        existing = by_filename.get(img_path.name, {})
        source = existing.get("source", "").strip()
        if source not in ("bin_in_situ", "community_upload"):
            source = "community_upload"

        rows.append(
            {
                "image_id": existing.get("image_id", "").strip() or img_path.stem,
                "file_name": img_path.name,
                "source": source,
                "material_class": "Unlabeled",
                "animal_visit": existing.get("animal_visit", "").strip() or "False",
                "mass_min_g": "",
                "mass_max_g": "",
                "mass_estimation_method": "none",
                "location": existing.get("location", "").strip() or "Gaborone",
                "timestamp": existing.get("timestamp", "").strip() or now_iso,
                "cc_by_4_consent": existing.get("cc_by_4_consent", "").strip() or "True",
                "review_status": "pending_review",
                "exif_stripped": existing.get("exif_stripped", "").strip() or "True",
                "max_dimension_px": existing.get("max_dimension_px", "").strip(),
                "notes": existing.get("notes", "").strip(),
            }
        )

    return image_paths, rows


def upload_raw_scenes(
    pending_dir: Path = DEFAULT_PENDING_DIR,
    hf_token: str = "",
    hf_repo: str = "",
    dry_run: bool = False,
    api: HfApi | None = None,
) -> dict[str, Any]:
    """Upload scrubbed scenes from pending_review/raw_scenes/ to HF raw_images/."""
    raw_scenes_dir = pending_dir / DEFAULT_RAW_SCENES_SUBDIR
    pending_csv = pending_dir / "metadata.csv"

    image_paths, new_rows = build_raw_scene_rows(raw_scenes_dir, pending_csv)

    if not dry_run:
        missing = []
        if not is_configured(hf_token):
            missing.append("HF_TOKEN")
        if not is_configured(hf_repo):
            missing.append("HF_DATASET_REPO")
        if missing:
            raise MissingConfigError(
                f"Missing required environment variable(s) in .env: {', '.join(missing)}. "
                "Copy .env.example to .env and set HF_TOKEN and HF_DATASET_REPO before uploading."
            )

    if not image_paths:
        return {
            "dry_run": dry_run,
            "repo_id": hf_repo,
            "files": [],
            "metadata_rows": 0,
            "uploaded": False,
        }

    if dry_run:
        preview_df = merge_raw_metadata(None, new_rows)
        return {
            "dry_run": True,
            "repo_id": hf_repo or "(HF_DATASET_REPO not set)",
            "files": [p.name for p in image_paths],
            "metadata_rows": len(preview_df),
            "metadata_df": preview_df,
            "uploaded": False,
        }

    existing_remote_df = fetch_remote_raw_metadata(hf_repo, hf_token) if api is None else None
    merged_df = merge_raw_metadata(existing_remote_df, new_rows)

    hf_api = api or HfApi(token=hf_token)
    with tempfile.TemporaryDirectory() as tmp_dir:
        staging_dir = Path(tmp_dir)
        for img_path in image_paths:
            shutil.copy2(img_path, staging_dir / img_path.name)
        merged_df.to_csv(staging_dir / "metadata.csv", index=False)

        hf_api.upload_folder(
            folder_path=str(staging_dir),
            path_in_repo="raw_images",
            repo_id=hf_repo,
            repo_type="dataset",
            allow_patterns=["*.jpg", "*.jpeg", "*.png", "metadata.csv"],
            commit_message=f"Upload {len(image_paths)} scrubbed raw scene(s) to raw_images/",
        )

    return {
        "dry_run": False,
        "repo_id": hf_repo,
        "files": [p.name for p in image_paths],
        "metadata_rows": len(merged_df),
        "metadata_df": merged_df,
        "uploaded": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Upload scrubbed raw scenes from pending_review/raw_scenes/ to "
            "raw_images/ in the Hugging Face dataset repository."
        )
    )
    parser.add_argument(
        "--pending-dir",
        type=Path,
        default=DEFAULT_PENDING_DIR,
        help="Path to pending_review directory (default: ./pending_review).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files and raw_images/metadata.csv rows without pushing to Hugging Face.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    token, repo_id = load_hf_config()

    if args.dry_run and (not is_configured(token) or not is_configured(repo_id)):
        print(
            "Note: HF_TOKEN and/or HF_DATASET_REPO not configured in .env "
            "(allowed during --dry-run preview)."
        )

    try:
        result = upload_raw_scenes(
            pending_dir=args.pending_dir,
            hf_token=token,
            hf_repo=repo_id,
            dry_run=args.dry_run,
        )
    except MissingConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    files = result["files"]
    if not files:
        print(
            f"No raw scene images found in {args.pending_dir / DEFAULT_RAW_SCENES_SUBDIR}. "
            "Nothing to upload."
        )
        return 0

    if args.dry_run:
        print(f"[DRY RUN] Target Hugging Face dataset: {result['repo_id']}")
        print(f"[DRY RUN] Would upload {len(files)} image(s) to raw_images/:")
        for fname in files:
            print(f"  - raw_images/{fname}")
        print(
            f"[DRY RUN] Would update raw_images/metadata.csv with {result['metadata_rows']} row(s) "
            "(material_class='Unlabeled', separate from root metadata.csv)."
        )
        return 0

    print(
        f"Uploaded {len(files)} raw scene(s) and raw_images/metadata.csv "
        f"({result['metadata_rows']} total row(s)) to {result['repo_id']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
