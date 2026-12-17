"""Botswana Waste Dataset — Streamlit Community Upload, Admin Review & Stats Portal."""

from __future__ import annotations

import hmac
import io
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Paths, schema constants, and configuration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

PENDING_DIR = REPO_ROOT / "pending_review"
PENDING_RAW_SCENES_DIR = PENDING_DIR / "raw_scenes"
PENDING_IMAGES_DIR = PENDING_DIR / "images"
PENDING_METADATA_CSV = PENDING_DIR / "metadata.csv"

APPROVED_DIR = REPO_ROOT / "approved"
APPROVED_IMAGES_DIR = APPROVED_DIR / "images"
APPROVED_METADATA_CSV = APPROVED_DIR / "metadata.csv"
APPROVED_RAW_IMAGES_DIR = APPROVED_DIR / "raw_images"
APPROVED_RAW_METADATA_CSV = APPROVED_RAW_IMAGES_DIR / "metadata.csv"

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
    "scene_type",
    "present_classes",
    "class_confidences",
    "notes",
]

DEFAULT_HF_DATASET_REPO = "Nyasha7ngorima/Botswana-Waste-Dataset"
MAX_IMAGE_DIM = 1280
COMMUNITY_VERIFY_THRESHOLD = 3
SPAM_HIDE_THRESHOLD = 2

UNLABELED_CLASS = "Unlabeled"
MULTI_CLASS_LABEL = "Multi_Class"
V1_CLASSES = [
    "PET",
    "HDPE",
    "Metal",
    "Paper_Cardboard",
    "Glass",
    "Organic",
    "Other",
]
PENDING_CLASS_OPTIONS = [UNLABELED_CLASS, *V1_CLASSES, MULTI_CLASS_LABEL]

ALLOWED_SOURCES = ["bin_in_situ", "community_upload"]

# Matches data/metadata_schema.json field-for-field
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
    "scene_type",
    "present_classes",
    "class_confidences",
    "notes",
]

PLACEHOLDER_SECRETS = {
    "",
    "your_huggingface_token_here",
    "change_me_strong_password",
    "your_username/botswana-waste-dataset",
}


# ---------------------------------------------------------------------------
# Environment / secret helpers (never log or print secret values)
# ---------------------------------------------------------------------------
def get_config_value(key: str, default: str = "") -> str:
    """Read a config value from environment variables or Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    try:
        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass
    return default


def is_configured_secret(value: str) -> bool:
    """Return True if a secret value is set and not an example placeholder."""
    return bool(value) and value not in PLACEHOLDER_SECRETS


# ---------------------------------------------------------------------------
# Image privacy & resizing helpers
# ---------------------------------------------------------------------------
def scrub_and_resize_image(
    raw_bytes: bytes,
    max_dim: int = MAX_IMAGE_DIM,
) -> tuple[bytes, int]:
    """Strip all EXIF/GPS metadata, convert to RGB, and resize longest edge <= max_dim.

    Returns:
        (clean_jpeg_bytes, actual_longest_edge_px)
    """
    with Image.open(io.BytesIO(raw_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)

        if oriented.mode in ("RGBA", "LA") or (
            oriented.mode == "P" and "transparency" in oriented.info
        ):
            rgba = oriented.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            rgb = background
        else:
            rgb = oriented.convert("RGB")

        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        # Rebuild from raw pixel bytes to guarantee zero EXIF/GPS/XMP/IPTC metadata
        clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
        longest_edge = max(clean.size)

        out = io.BytesIO()
        clean.save(out, format="JPEG", quality=88, optimize=True)
        return out.getvalue(), longest_edge


# ---------------------------------------------------------------------------
# CSV & local staging helpers
# ---------------------------------------------------------------------------
def safe_image_name(file_name: str) -> str:
    """Restrict image filenames to a single path segment."""
    return Path(file_name).name


def is_ai_crop_row(row: dict[str, Any] | pd.Series) -> bool:
    """Return True if a metadata row represents an AI-cropped item."""
    return bool(str(row.get("parent_image_id", "")).strip())


def resolve_pending_image_path(
    row: dict[str, Any] | pd.Series,
    pending_dir: Path = PENDING_DIR,
) -> Path | None:
    """Locate an image inside pending_review/ (either raw_scenes/ or images/)."""
    safe_name = safe_image_name(str(row.get("file_name", "")))
    if not safe_name:
        return None

    candidates = (
        [
            pending_dir / "images" / safe_name,
            pending_dir / "raw_scenes" / safe_name,
            pending_dir / safe_name,
        ]
        if is_ai_crop_row(row)
        else [
            pending_dir / "raw_scenes" / safe_name,
            pending_dir / "images" / safe_name,
            pending_dir / safe_name,
        ]
    )
    for path in candidates:
        if path.exists():
            return path
    return None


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
    """Atomically save a metadata DataFrame to disk."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.reindex(columns=METADATA_COLUMNS, fill_value="")
    tmp_path = csv_path.with_suffix(".csv.tmp")
    ordered.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def append_metadata_row(row: dict[str, Any], csv_path: Path) -> pd.DataFrame:
    """Append a single metadata record to csv_path and return the updated DataFrame."""
    df = load_metadata_df(csv_path)
    normalized = {
        col: ("" if row.get(col) is None else str(row.get(col)))
        for col in METADATA_COLUMNS
    }
    updated = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True)
    save_metadata_df(updated, csv_path)
    return updated


def save_pending_scene(
    raw_bytes: bytes,
    location: str,
    cc_by_4_consent: bool,
    pending_dir: Path = PENDING_DIR,
) -> dict[str, Any]:
    """Scrub, resize, and quarantine a community scene strictly under pending_review/raw_scenes/."""
    if not cc_by_4_consent:
        raise ValueError("Explicit CC BY 4.0 consent is required.")

    clean_bytes, longest_edge = scrub_and_resize_image(raw_bytes, max_dim=MAX_IMAGE_DIM)

    now_utc = datetime.now(timezone.utc)
    image_id = f"scene_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    file_name = f"{image_id}.jpg"

    raw_scenes_dir = pending_dir / "raw_scenes"
    raw_scenes_dir.mkdir(parents=True, exist_ok=True)
    (raw_scenes_dir / file_name).write_bytes(clean_bytes)

    row: dict[str, Any] = {
        "image_id": image_id,
        "file_name": file_name,
        "source": "community_upload",
        "material_class": UNLABELED_CLASS,
        "animal_visit": False,
        "mass_min_g": "",
        "mass_max_g": "",
        "mass_estimation_method": "none",
        "location": location.strip() or "Gaborone",
        "timestamp": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cc_by_4_consent": True,
        "review_status": "pending_review",
        "exif_stripped": True,
        "max_dimension_px": longest_edge,
        "parent_image_id": "",
        "item_name": "",
        "bbox": "",
        "ai_confidence": "",
        "image_dhash": "",
        "verification_votes": "0",
        "spam_flags": "0",
        "scene_type": "clustered_bin",
        "present_classes": "",
        "class_confidences": "",
        "notes": "",
    }

    append_metadata_row(row, pending_dir / "metadata.csv")
    return row


def save_pending_scenes_batch(
    files_bytes: list[bytes],
    location: str,
    cc_by_4_consent: bool,
    pending_dir: Path = PENDING_DIR,
) -> list[dict[str, Any]]:
    """Scrub and quarantine one or more uploaded scenes into pending_review/raw_scenes/."""
    if not files_bytes:
        raise ValueError("At least one image is required.")
    if not cc_by_4_consent:
        raise ValueError("Explicit CC BY 4.0 consent is required.")

    saved_rows: list[dict[str, Any]] = []
    for raw_bytes in files_bytes:
        saved_rows.append(
            save_pending_scene(
                raw_bytes=raw_bytes,
                location=location,
                cc_by_4_consent=cc_by_4_consent,
                pending_dir=pending_dir,
            )
        )
    return saved_rows


def mirror_pending_scenes_to_staging(
    saved_rows: list[dict[str, Any]],
    pending_dir: Path = PENDING_DIR,
    hf_token: str = "",
    hf_staging_repo: str = "",
    hf_public_repo: str = DEFAULT_HF_DATASET_REPO,
    api: HfApi | None = None,
) -> tuple[bool, str]:
    """Optionally mirror newly uploaded pending raw_scenes to a PRIVATE HF_STAGING_REPO.

    Protects ephemeral cloud deployments (e.g., Streamlit Community Cloud) from losing
    pending uploads on restart while strictly blocking any upload to the public dataset repo.
    """
    staging_repo = hf_staging_repo.strip()
    if not is_configured_secret(staging_repo):
        return False, "Local-only pending staging (HF_STAGING_REPO not set)."

    blocked_public_repos = {
        DEFAULT_HF_DATASET_REPO.lower(),
        hf_public_repo.strip().lower(),
    }
    if staging_repo.lower() in blocked_public_repos:
        raise ValueError(
            "Refusing to mirror unreviewed pending uploads to the public dataset repo. "
            "Set HF_STAGING_REPO to a separate PRIVATE Hugging Face dataset repository."
        )

    if api is None and not is_configured_secret(hf_token):
        return False, "Local-only pending staging (HF_TOKEN not set for HF_STAGING_REPO)."

    try:
        hf_api = api or HfApi(token=hf_token)
        raw_scenes_dir = pending_dir / "raw_scenes"
        pending_csv = pending_dir / "metadata.csv"

        for row in saved_rows:
            safe_name = safe_image_name(str(row["file_name"]))
            img_path = raw_scenes_dir / safe_name
            if img_path.exists():
                hf_api.upload_file(
                    path_or_fileobj=str(img_path),
                    path_in_repo=f"pending_review/raw_scenes/{safe_name}",
                    repo_id=staging_repo,
                    repo_type="dataset",
                    commit_message=f"Stage pending raw scene {safe_name}",
                )

        if pending_csv.exists():
            hf_api.upload_file(
                path_or_fileobj=str(pending_csv),
                path_in_repo="pending_review/metadata.csv",
                repo_id=staging_repo,
                repo_type="dataset",
                commit_message=f"Update pending_review/metadata.csv (+{len(saved_rows)} scene(s))",
            )
        return True, f"Mirrored {len(saved_rows)} pending photo(s) to private staging repo `{staging_repo}`."
    except Exception as exc:
        return (
            False,
            f"Saved locally to pending_review/, but cloud staging mirror failed: {type(exc).__name__}: {exc}",
        )


def approve_pending_item(
    image_id: str,
    updated_material_class: str,
    updated_animal_visit: bool = False,
    updated_item_name: str | None = None,
    updated_present_classes: list[str] | None = None,
    updated_scene_type: str | None = None,
    pending_dir: Path = PENDING_DIR,
    approved_dir: Path = APPROVED_DIR,
    hf_token: str = "",
    hf_repo: str = "",
) -> tuple[bool, str]:
    """Move a reviewed scene or item from pending_review/ to approved/ and optionally sync to HF."""
    normalized_classes = normalize_present_classes(updated_present_classes)
    if normalized_classes:
        effective_material_class = summarize_material_class(normalized_classes)
    else:
        effective_material_class = updated_material_class
        if effective_material_class in V1_CLASSES:
            normalized_classes = [effective_material_class]

    valid_approved_classes = set(V1_CLASSES) | {MULTI_CLASS_LABEL}
    if (
        effective_material_class == UNLABELED_CLASS
        or effective_material_class not in valid_approved_classes
        or (effective_material_class == MULTI_CLASS_LABEL and len(normalized_classes) < 2)
    ):
        return (
            False,
            "Cannot approve an item while material_class is 'Unlabeled'. "
            "Please select at least one V1 waste material class first.",
        )

    pending_csv = pending_dir / "metadata.csv"
    approved_csv = approved_dir / "metadata.csv"

    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return False, f"Pending item '{image_id}' was not found."

    idx = matches[0]
    row = pending_df.loc[idx].to_dict()
    safe_name = safe_image_name(row["file_name"])

    src_img = resolve_pending_image_path(row, pending_dir=pending_dir)
    if src_img is None or not src_img.exists():
        return False, f"Pending image file '{safe_name}' is missing on disk."

    dst_images_dir = approved_dir / "images"
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_img = dst_images_dir / safe_name

    shutil.move(str(src_img), str(dst_img))

    row["material_class"] = effective_material_class
    row["present_classes"] = json.dumps(normalized_classes)
    if updated_scene_type in ("clustered_bin", "single_item"):
        row["scene_type"] = updated_scene_type
    elif not str(row.get("scene_type", "")).strip():
        row["scene_type"] = "clustered_bin" if (len(normalized_classes) > 1 or not is_ai_crop_row(row)) else "single_item"
    row["animal_visit"] = str(bool(updated_animal_visit))
    if updated_item_name is not None:
        row["item_name"] = updated_item_name.strip()
    row["review_status"] = "approved"

    append_metadata_row(row, approved_csv)
    remaining_df = pending_df.drop(index=idx).reset_index(drop=True)
    save_metadata_df(remaining_df, pending_csv)

    if is_configured_secret(hf_token) and is_configured_secret(hf_repo):
        try:
            api = HfApi(token=hf_token)
            api.upload_file(
                path_or_fileobj=str(dst_img),
                path_in_repo=f"data/images/{safe_name}",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Add approved image {safe_name}",
            )
            api.upload_file(
                path_or_fileobj=str(approved_csv),
                path_in_repo="metadata.csv",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Update metadata.csv with approved record {image_id}",
            )
            return (
                True,
                f"Approved '{safe_name}', saved to approved/, and uploaded to Hugging Face ({hf_repo}).",
            )
        except Exception as exc:
            return (
                True,
                f"Approved '{safe_name}' locally in approved/, but Hugging Face upload failed: "
                f"{type(exc).__name__}: {exc}",
            )

    return (
        True,
        f"Approved '{safe_name}' and saved locally to approved/. "
        "(Local mode: set HF_TOKEN and HF_DATASET_REPO in .env to enable Hugging Face sync.)",
    )


def reject_pending_item(
    image_id: str,
    pending_dir: Path = PENDING_DIR,
) -> tuple[bool, str]:
    """Delete a pending scene or AI crop and remove its row from pending_review/metadata.csv."""
    pending_csv = pending_dir / "metadata.csv"
    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return False, f"Pending item '{image_id}' was not found."

    idx = matches[0]
    row = pending_df.loc[idx].to_dict()
    safe_name = safe_image_name(row["file_name"])
    img_path = resolve_pending_image_path(row, pending_dir=pending_dir)
    if img_path is not None and img_path.exists():
        img_path.unlink()

    remaining_df = pending_df.drop(index=idx).reset_index(drop=True)
    save_metadata_df(remaining_df, pending_csv)
    return True, f"Rejected and removed '{safe_name}' from pending_review/."


def _load_raw_metadata_df(csv_path: Path) -> pd.DataFrame:
    """Load raw_images/metadata.csv preserving exact raw metadata column order."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=RAW_METADATA_COLUMNS)
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    for col in RAW_METADATA_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[RAW_METADATA_COLUMNS].copy()


def _save_raw_metadata_df(df: pd.DataFrame, csv_path: Path) -> None:
    """Atomically save raw_images/metadata.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.reindex(columns=RAW_METADATA_COLUMNS, fill_value="")
    tmp_path = csv_path.with_suffix(".csv.tmp")
    ordered.to_csv(tmp_path, index=False)
    os.replace(tmp_path, csv_path)


def upload_raw_scene_to_hf_raw_images(
    image_id: str,
    pending_dir: Path = PENDING_DIR,
    approved_dir: Path = APPROVED_DIR,
    hf_token: str = "",
    hf_repo: str = "",
    api: HfApi | None = None,
) -> tuple[bool, str]:
    """Move a reviewed raw scene to approved/raw_images/ and upload to HF raw_images/.

    Keeps unlabeled raw scenes strictly separate from the clean labeled
    approved/metadata.csv and root metadata.csv on Hugging Face.
    """
    pending_csv = pending_dir / "metadata.csv"
    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return False, f"Pending item '{image_id}' was not found."

    idx = matches[0]
    row = pending_df.loc[idx].to_dict()
    safe_name = safe_image_name(row["file_name"])

    src_img = resolve_pending_image_path(row, pending_dir=pending_dir)
    if src_img is None or not src_img.exists():
        return False, f"Pending image file '{safe_name}' is missing on disk."

    dst_raw_dir = approved_dir / "raw_images"
    dst_raw_dir.mkdir(parents=True, exist_ok=True)
    dst_img = dst_raw_dir / safe_name
    raw_csv = dst_raw_dir / "metadata.csv"

    shutil.move(str(src_img), str(dst_img))

    raw_record = {
        "image_id": row["image_id"],
        "file_name": safe_name,
        "source": row["source"] or "community_upload",
        "material_class": UNLABELED_CLASS,
        "animal_visit": row.get("animal_visit", "False") or "False",
        "mass_min_g": "",
        "mass_max_g": "",
        "mass_estimation_method": "none",
        "location": row.get("location", "Gaborone") or "Gaborone",
        "timestamp": row.get("timestamp", ""),
        "cc_by_4_consent": row.get("cc_by_4_consent", "True") or "True",
        "review_status": "pending_review",
        "exif_stripped": row.get("exif_stripped", "True") or "True",
        "max_dimension_px": row.get("max_dimension_px", ""),
        "notes": row.get("notes", ""),
    }

    local_raw_df = _load_raw_metadata_df(raw_csv)
    updated_raw_df = pd.concat([local_raw_df, pd.DataFrame([raw_record])], ignore_index=True)
    updated_raw_df = updated_raw_df.drop_duplicates(subset=["file_name"], keep="last").reset_index(
        drop=True
    )
    _save_raw_metadata_df(updated_raw_df, raw_csv)

    remaining_df = pending_df.drop(index=idx).reset_index(drop=True)
    save_metadata_df(remaining_df, pending_csv)

    can_upload = api is not None or (
        is_configured_secret(hf_token) and is_configured_secret(hf_repo)
    )
    if can_upload:
        try:
            hf_api = api or HfApi(token=hf_token)
            if api is None:
                try:
                    remote_path = hf_hub_download(
                        repo_id=hf_repo,
                        filename="raw_images/metadata.csv",
                        repo_type="dataset",
                        token=hf_token,
                    )
                    remote_df = _load_raw_metadata_df(Path(remote_path))
                    merged = pd.concat([remote_df, updated_raw_df], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["file_name"], keep="last").reset_index(
                        drop=True
                    )
                    _save_raw_metadata_df(merged, raw_csv)
                except Exception:
                    pass

            hf_api.upload_file(
                path_or_fileobj=str(dst_img),
                path_in_repo=f"raw_images/{safe_name}",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Add reviewed raw scene raw_images/{safe_name}",
            )
            hf_api.upload_file(
                path_or_fileobj=str(raw_csv),
                path_in_repo="raw_images/metadata.csv",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Update raw_images/metadata.csv with {image_id}",
            )
            return (
                True,
                f"Uploaded '{safe_name}' to raw_images/{safe_name} and updated raw_images/metadata.csv on {hf_repo}.",
            )
        except Exception as exc:
            return (
                True,
                f"Saved reviewed raw scene '{safe_name}' locally in approved/raw_images/, "
                f"but Hugging Face upload failed: {type(exc).__name__}: {exc}",
            )

    return (
        True,
        f"Saved reviewed raw scene '{safe_name}' locally to approved/raw_images/. "
        "(Local mode: set HF_TOKEN and HF_DATASET_REPO in .env to upload to HF raw_images/.)",
    )


def format_confidence(raw_conf: str) -> str:
    """Format an ai_confidence string as a clean percentage."""
    text = str(raw_conf).strip()
    if not text:
        return "—"
    try:
        val = float(text)
        return f"{val * 100:.1f}%"
    except ValueError:
        return text


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        text = str(val).strip()
        return int(float(text)) if text else default
    except (ValueError, TypeError):
        return default


def normalize_present_classes(classes: list[str] | set[str] | None) -> list[str]:
    """Return deduplicated V1 classes in canonical V1_CLASSES order."""
    if not classes:
        return []
    valid = {str(c).strip() for c in classes if str(c).strip() in V1_CLASSES}
    return [c for c in V1_CLASSES if c in valid]


def summarize_material_class(present_classes: list[str]) -> str:
    """Return 'Unlabeled', single V1 class, or 'Multi_Class' for multi-label rows."""
    ordered = normalize_present_classes(present_classes)
    if not ordered:
        return UNLABELED_CLASS
    if len(ordered) == 1:
        return ordered[0]
    return MULTI_CLASS_LABEL


def parse_present_classes(raw_val: Any, fallback_material_class: str = "") -> list[str]:
    """Parse present_classes from JSON/comma string or fall back to single material_class."""
    if isinstance(raw_val, (list, tuple, set)):
        parsed_list = normalize_present_classes(list(raw_val))
        if parsed_list:
            return parsed_list
    else:
        text = str(raw_val or "").strip()
        if text:
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    parsed_list = normalize_present_classes(loaded)
                    if parsed_list:
                        return parsed_list
            except json.JSONDecodeError:
                parsed_list = normalize_present_classes(
                    [part.strip() for part in text.split(",") if part.strip()]
                )
                if parsed_list:
                    return parsed_list
    if fallback_material_class in V1_CLASSES:
        return [fallback_material_class]
    return []


def parse_class_confidences(raw_val: Any) -> dict[str, float]:
    """Parse per-class AI confidences dict from JSON string or dict."""
    if raw_val is None:
        return {}
    data = raw_val
    if not isinstance(data, dict):
        text = str(raw_val).strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {}
    if not isinstance(data, dict):
        return {}
    cleaned: dict[str, float] = {}
    for k, v in data.items():
        if k in V1_CLASSES:
            try:
                cleaned[k] = round(max(0.0, min(1.0, float(v))), 4)
            except (TypeError, ValueError):
                continue
    return cleaned


def compute_category_counts(approved_df: pd.DataFrame) -> pd.Series:
    """Count all tagged V1 waste categories, exploding multi-label present_classes rows."""
    counts: dict[str, int] = {cls: 0 for cls in V1_CLASSES}
    if approved_df.empty:
        return pd.Series(counts, dtype=int)

    for _, r in approved_df.iterrows():
        classes = parse_present_classes(
            r.get("present_classes", ""),
            fallback_material_class=str(r.get("material_class", "")).strip(),
        )
        for cls in classes:
            if cls in counts:
                counts[cls] += 1
    return pd.Series(counts, dtype=int)


def get_community_verifiable_df(
    pending_df: pd.DataFrame,
    excluded_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Return pending items eligible for public Community Verify (spam_flags < 2)."""
    if pending_df.empty:
        return pd.DataFrame(columns=METADATA_COLUMNS)

    df = pending_df.copy()
    spam_counts = df["spam_flags"].apply(lambda v: _safe_int(v, 0))
    eligible = df[spam_counts < SPAM_HIDE_THRESHOLD].copy()

    if excluded_ids:
        eligible = eligible[~eligible["image_id"].isin(excluded_ids)].copy()

    if eligible.empty:
        return eligible.reset_index(drop=True)

    # Prioritize items that already have AI-suggested present_classes or a V1 label
    has_label = eligible.apply(
        lambda r: bool(
            parse_present_classes(
                r.get("present_classes", ""),
                fallback_material_class=str(r.get("material_class", "")).strip(),
            )
        ),
        axis=1,
    )
    eligible = eligible.assign(_has_label=has_label).sort_values(
        by="_has_label", ascending=False, kind="stable"
    ).drop(columns=["_has_label"])
    return eligible.reset_index(drop=True)


def _promote_community_verified_row(
    row: dict[str, Any],
    idx: int,
    pending_df: pd.DataFrame,
    pending_dir: Path,
    approved_dir: Path,
    hf_token: str,
    hf_repo: str,
    api: HfApi | None,
) -> dict[str, Any]:
    """Promote a 3-vote verified item from pending_review/ to approved/ and optional HF sync."""
    pending_csv = pending_dir / "metadata.csv"
    approved_csv = approved_dir / "metadata.csv"
    safe_name = safe_image_name(row["file_name"])
    src_img = resolve_pending_image_path(row, pending_dir=pending_dir)
    if src_img is None or not src_img.exists():
        return {
            "ok": False,
            "promoted": False,
            "hidden_spam": False,
            "message": f"Pending image file '{safe_name}' is missing on disk.",
        }

    dst_images_dir = approved_dir / "images"
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_img = dst_images_dir / safe_name
    shutil.move(str(src_img), str(dst_img))

    row["review_status"] = "community_verified"
    append_metadata_row(row, approved_csv)
    remaining_df = pending_df.drop(index=idx).reset_index(drop=True)
    save_metadata_df(remaining_df, pending_csv)

    can_upload = api is not None or (
        is_configured_secret(hf_token) and is_configured_secret(hf_repo)
    )
    hf_note = ""
    if can_upload:
        try:
            hf_api = api or HfApi(token=hf_token)
            hf_api.upload_file(
                path_or_fileobj=str(dst_img),
                path_in_repo=f"data/images/{safe_name}",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Community verified image {safe_name}",
            )
            hf_api.upload_file(
                path_or_fileobj=str(approved_csv),
                path_in_repo="metadata.csv",
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Update metadata.csv with community_verified {row['image_id']}",
            )
            hf_note = f" Synced to `{hf_repo}`."
        except Exception as exc:
            hf_note = f" (Saved locally; HF sync failed: {type(exc).__name__}.)"

    votes = _safe_int(row.get("verification_votes", COMMUNITY_VERIFY_THRESHOLD))
    spam = _safe_int(row.get("spam_flags", 0))
    label_summary = row.get("material_class", "")
    return {
        "ok": True,
        "promoted": True,
        "hidden_spam": False,
        "verification_votes": votes,
        "spam_flags": spam,
        "review_status": "community_verified",
        "material_class": label_summary,
        "present_classes": parse_present_classes(row.get("present_classes", ""), label_summary),
        "message": (
            f"Reached {votes}/{COMMUNITY_VERIFY_THRESHOLD} matching confirmations! "
            f"Promoted `{safe_name}` as `community_verified` (`{label_summary}`).{hf_note}"
        ),
    }


def cast_community_vote(
    image_id: str,
    action: str,
    suggested_class: str | None = None,
    selected_classes: list[str] | None = None,
    pending_dir: Path = PENDING_DIR,
    approved_dir: Path = APPROVED_DIR,
    hf_token: str = "",
    hf_repo: str = "",
    api: HfApi | None = None,
) -> dict[str, Any]:
    """Apply a community verification vote ('confirm_checklist', 'confirm', 'suggest', or 'spam').

    - confirm_checklist: compares normalized selected_classes against current present_classes;
      matching checklist increments verification_votes and auto-promotes with
      review_status='community_verified' at 3 matching confirmations. Adjusted checklist updates
      present_classes and resets verification_votes to 1.
    - confirm / suggest: backward-compatible single-class vote actions.
    - spam: increments spam_flags; items with >= 2 flags are hidden from Community Verify.
    """
    pending_csv = pending_dir / "metadata.csv"
    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return {"ok": False, "promoted": False, "hidden_spam": False, "message": f"Item '{image_id}' not found."}

    idx = matches[0]
    row = pending_df.loc[idx].to_dict()
    votes = _safe_int(row.get("verification_votes", 0))
    spam = _safe_int(row.get("spam_flags", 0))
    current_class = str(row.get("material_class", "")).strip()
    existing_classes = parse_present_classes(
        row.get("present_classes", ""),
        fallback_material_class=current_class,
    )

    if action == "spam":
        spam += 1
        pending_df.loc[idx, "spam_flags"] = str(spam)
        save_metadata_df(pending_df, pending_csv)
        hidden = spam >= SPAM_HIDE_THRESHOLD
        msg = (
            f"Flagged as spam ({spam}/{SPAM_HIDE_THRESHOLD}) — item hidden from Community Verify."
            if hidden
            else f"Flagged as spam ({spam}/{SPAM_HIDE_THRESHOLD})."
        )
        return {
            "ok": True,
            "promoted": False,
            "hidden_spam": hidden,
            "verification_votes": votes,
            "spam_flags": spam,
            "message": msg,
        }

    if action == "confirm_checklist":
        chosen = normalize_present_classes(selected_classes)
        if not chosen:
            return {
                "ok": False,
                "promoted": False,
                "hidden_spam": False,
                "message": "Tick at least one V1 waste category before confirming the checklist.",
            }
        summary_cls = summarize_material_class(chosen)
        row["present_classes"] = json.dumps(chosen)
        row["material_class"] = summary_cls
        if not str(row.get("scene_type", "")).strip():
            row["scene_type"] = "clustered_bin" if (len(chosen) > 1 or not is_ai_crop_row(row)) else "single_item"

        if chosen == existing_classes and existing_classes:
            votes += 1
            row["verification_votes"] = str(votes)
            if votes >= COMMUNITY_VERIFY_THRESHOLD:
                return _promote_community_verified_row(
                    row=row,
                    idx=idx,
                    pending_df=pending_df,
                    pending_dir=pending_dir,
                    approved_dir=approved_dir,
                    hf_token=hf_token,
                    hf_repo=hf_repo,
                    api=api,
                )
            pending_df.loc[idx, "present_classes"] = row["present_classes"]
            pending_df.loc[idx, "material_class"] = summary_cls
            pending_df.loc[idx, "scene_type"] = row["scene_type"]
            pending_df.loc[idx, "verification_votes"] = str(votes)
            save_metadata_df(pending_df, pending_csv)
            return {
                "ok": True,
                "promoted": False,
                "hidden_spam": False,
                "verification_votes": votes,
                "spam_flags": spam,
                "material_class": summary_cls,
                "present_classes": chosen,
                "message": (
                    f"Confirmed checklist `{', '.join(chosen)}` "
                    f"({votes}/{COMMUNITY_VERIFY_THRESHOLD} matching votes)."
                ),
            }

        # Checklist was adjusted or set for the first time -> record as vote 1/3
        pending_df.loc[idx, "present_classes"] = row["present_classes"]
        pending_df.loc[idx, "material_class"] = summary_cls
        pending_df.loc[idx, "scene_type"] = row["scene_type"]
        pending_df.loc[idx, "verification_votes"] = "1"
        save_metadata_df(pending_df, pending_csv)
        return {
            "ok": True,
            "promoted": False,
            "hidden_spam": False,
            "verification_votes": 1,
            "spam_flags": spam,
            "material_class": summary_cls,
            "present_classes": chosen,
            "message": (
                f"Saved updated checklist `{', '.join(chosen)}` "
                f"(1/{COMMUNITY_VERIFY_THRESHOLD} votes)."
            ),
        }

    if action == "suggest":
        if not suggested_class or suggested_class not in V1_CLASSES:
            return {
                "ok": False,
                "promoted": False,
                "hidden_spam": False,
                "message": "Please pick a valid V1 material class when suggesting a label.",
            }
        pending_df.loc[idx, "material_class"] = suggested_class
        pending_df.loc[idx, "present_classes"] = json.dumps([suggested_class])
        pending_df.loc[idx, "verification_votes"] = "1"
        save_metadata_df(pending_df, pending_csv)
        return {
            "ok": True,
            "promoted": False,
            "hidden_spam": False,
            "material_class": suggested_class,
            "present_classes": [suggested_class],
            "verification_votes": 1,
            "spam_flags": spam,
            "message": f"Updated label to `{suggested_class}` (1/{COMMUNITY_VERIFY_THRESHOLD} votes).",
        }

    if action == "confirm":
        if not existing_classes:
            return {
                "ok": False,
                "promoted": False,
                "hidden_spam": False,
                "message": "Item is currently `Unlabeled` — select at least one V1 class first.",
            }
        votes += 1
        row["verification_votes"] = str(votes)
        row["present_classes"] = json.dumps(existing_classes)
        row["material_class"] = summarize_material_class(existing_classes)

        if votes >= COMMUNITY_VERIFY_THRESHOLD:
            return _promote_community_verified_row(
                row=row,
                idx=idx,
                pending_df=pending_df,
                pending_dir=pending_dir,
                approved_dir=approved_dir,
                hf_token=hf_token,
                hf_repo=hf_repo,
                api=api,
            )

        pending_df.loc[idx, "verification_votes"] = str(votes)
        pending_df.loc[idx, "present_classes"] = row["present_classes"]
        pending_df.loc[idx, "material_class"] = row["material_class"]
        save_metadata_df(pending_df, pending_csv)
        return {
            "ok": True,
            "promoted": False,
            "hidden_spam": False,
            "verification_votes": votes,
            "spam_flags": spam,
            "material_class": row["material_class"],
            "present_classes": existing_classes,
            "message": f"Confirmed `{row['material_class']}` ({votes}/{COMMUNITY_VERIFY_THRESHOLD} votes).",
        }

    return {"ok": False, "promoted": False, "hidden_spam": False, "message": f"Unknown action: {action!r}"}


# ---------------------------------------------------------------------------
# UI Tabs
# ---------------------------------------------------------------------------
def render_contribute_tab() -> None:
    """Render Tab 1: Effortless multi-photo community upload form."""
    st.subheader("Contribute Waste Photos")
    st.caption(
        "Snap or drop photos of bins or littered waste — no sorting or labeling required. "
        "All uploads have EXIF/GPS metadata stripped, are resized to <= 1280px, and enter "
        "the local `pending_review/raw_scenes/` queue for AI cropping and admin review."
    )

    if "contrib_nonce" not in st.session_state:
        st.session_state["contrib_nonce"] = 0
    nonce = st.session_state["contrib_nonce"]

    if st.session_state.get("contrib_success"):
        st.success(st.session_state.pop("contrib_success"))

    camera_file = st.camera_input(
        "Take a photo with your camera",
        key=f"camera_input_{nonce}",
    )
    uploaded_files = st.file_uploader(
        "Or upload one or more photos from your device",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"file_uploader_{nonce}",
    )

    selected_files = []
    if camera_file is not None:
        selected_files.append(camera_file)
    if uploaded_files:
        selected_files.extend(uploaded_files)

    if selected_files:
        st.caption(f"Ready to upload: **{len(selected_files)}** photo(s)")
        preview_cols = st.columns(min(len(selected_files), 3))
        for i, fobj in enumerate(selected_files[:6]):
            with preview_cols[i % len(preview_cols)]:
                st.image(fobj, width="stretch")
        if len(selected_files) > 6:
            st.caption(f"...and {len(selected_files) - 6} more photo(s).")

    with st.form(key=f"contribute_form_{nonce}"):
        location = st.text_input(
            "City / Area",
            value="Gaborone",
            max_chars=120,
            help="Coarse area only (e.g., Gaborone - Main Mall). Never enter personal addresses.",
        )
        cc_by_4_consent = st.checkbox(
            "I confirm I own these photos and consent to release them publicly under the CC BY 4.0 license.",
            value=False,
        )

        submitted = st.form_submit_button(
            "Submit Photo(s) to Review Queue",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not selected_files:
            st.error("Please take a photo or upload at least one JPG/PNG image before submitting.")
            return
        if not cc_by_4_consent:
            st.error("Submission blocked: you must check the CC BY 4.0 consent box.")
            return

        try:
            saved_rows = save_pending_scenes_batch(
                files_bytes=[f.getvalue() for f in selected_files],
                location=location,
                cc_by_4_consent=cc_by_4_consent,
            )
        except Exception as exc:
            st.error(f"Could not process photo(s): {type(exc).__name__}: {exc}")
            return

        hf_token = get_config_value("HF_TOKEN")
        hf_staging_repo = get_config_value("HF_STAGING_REPO")
        hf_public_repo = get_config_value("HF_DATASET_REPO", DEFAULT_HF_DATASET_REPO)
        mirror_note = ""
        if is_configured_secret(hf_staging_repo):
            try:
                mirrored, mirror_msg = mirror_pending_scenes_to_staging(
                    saved_rows=saved_rows,
                    hf_token=hf_token,
                    hf_staging_repo=hf_staging_repo,
                    hf_public_repo=hf_public_repo,
                )
                mirror_note = f" ({mirror_msg})" if mirrored else f" — {mirror_msg}"
            except ValueError as exc:
                mirror_note = f" — Warning: {exc}"

        st.session_state["contrib_nonce"] = nonce + 1
        st.session_state["contrib_success"] = (
            f"Thank you! Saved **{len(saved_rows)}** scrubbed photo(s) (EXIF stripped, <= 1280px, "
            "`Unlabeled`) to local `pending_review/raw_scenes/` for AI cropping and admin review."
            f"{mirror_note}"
        )
        st.rerun()


def render_community_verify_tab() -> None:
    """Render public Community Verify multi-label checklist tab (no password required)."""
    st.subheader("Community Verify (Multi-Label Checklist)")
    st.caption(
        "Tick every V1 waste category visible in the bin photo — no login required. "
        f"Photos reaching **{COMMUNITY_VERIFY_THRESHOLD} matching checklist confirmations** "
        "automatically promote as `community_verified`; photos flagged as spam twice are hidden."
    )

    if "community_voted_ids" not in st.session_state:
        st.session_state["community_voted_ids"] = set()

    if st.session_state.get("community_feedback"):
        level, msg = st.session_state.pop("community_feedback")
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    pending_df = load_metadata_df(PENDING_METADATA_CSV)
    verifiable_df = get_community_verifiable_df(
        pending_df,
        excluded_ids=st.session_state["community_voted_ids"],
    )

    if verifiable_df.empty:
        st.info(
            "You're all caught up! No pending photos currently need community verification "
            "(or you've already voted on all available photos in this session)."
        )
        return

    row = verifiable_df.iloc[0]
    image_id = row["image_id"]
    safe_name = safe_image_name(row["file_name"])
    img_path = resolve_pending_image_path(row, pending_dir=PENDING_DIR)
    current_class = row["material_class"] or UNLABELED_CLASS
    suggested_classes = parse_present_classes(
        row.get("present_classes", ""),
        fallback_material_class=current_class,
    )
    class_confs = parse_class_confidences(row.get("class_confidences", ""))
    votes = _safe_int(row.get("verification_votes", 0))

    st.caption(f"Photos waiting for verification: **{len(verifiable_df)}** · Showing 1 of {len(verifiable_df)}")

    img_col, vote_col = st.columns([3, 2])
    with img_col:
        if img_path is not None and img_path.exists():
            st.image(str(img_path), caption=safe_name, width="stretch")
        else:
            st.error(f"Image file `{safe_name}` was not found in staging.")

    with vote_col:
        st.markdown(f"**Location:** {row['location'] or 'Gaborone'}")
        st.markdown(f"**Matching Confirmations:** `{votes} / {COMMUNITY_VERIFY_THRESHOLD}`")
        if suggested_classes:
            st.markdown(f"**AI / Current Checklist:** `{', '.join(suggested_classes)}`")
        else:
            st.caption("No AI tags yet — tick all visible waste categories below.")

        st.markdown("**Visible Waste Categories (V1 Checklist):**")
        checked_classes: list[str] = []
        for cls in V1_CLASSES:
            conf_str = f" (AI: {class_confs[cls] * 100:.0f}%)" if cls in class_confs else ""
            is_checked = st.checkbox(
                f"{cls}{conf_str}",
                value=(cls in suggested_classes),
                key=f"cv_chk_{image_id}_{cls}",
            )
            if is_checked:
                checked_classes.append(cls)

        confirm_clicked = st.button(
            "Confirm Checklist",
            type="primary",
            disabled=(len(checked_classes) == 0),
            width="stretch",
            key=f"cv_confirm_checklist_{image_id}",
        )
        if not checked_classes:
            st.caption("Tick at least one waste category to confirm.")

        spam_clicked = st.button(
            "Flag Spam",
            width="stretch",
            key=f"cv_spam_{image_id}",
        )

    hf_token = get_config_value("HF_TOKEN")
    hf_repo = get_config_value("HF_DATASET_REPO", DEFAULT_HF_DATASET_REPO)

    if confirm_clicked:
        res = cast_community_vote(
            image_id=image_id,
            action="confirm_checklist",
            selected_classes=checked_classes,
            hf_token=hf_token,
            hf_repo=hf_repo,
        )
        if res["ok"]:
            st.session_state["community_voted_ids"].add(image_id)
        st.session_state["community_feedback"] = (
            "success" if res.get("promoted") else ("info" if res["ok"] else "warning"),
            res["message"],
        )
        st.rerun()

    if spam_clicked:
        res = cast_community_vote(
            image_id=image_id,
            action="spam",
        )
        if res["ok"]:
            st.session_state["community_voted_ids"].add(image_id)
        st.session_state["community_feedback"] = ("warning", res["message"])
        st.rerun()


def render_admin_tab() -> None:
    """Render Tab 2: Password-protected admin moderation queue (raw scenes + AI crops)."""
    st.subheader("Admin Review Queue")

    admin_password = get_config_value("ADMIN_PASSWORD")
    if not is_configured_secret(admin_password):
        st.warning(
            "**Admin review is disabled:** `ADMIN_PASSWORD` is not configured. "
            "Copy `.env.example` to `.env` and set a strong `ADMIN_PASSWORD` "
            "(or configure `ADMIN_PASSWORD` in Hugging Face Space Secrets), then restart the app."
        )
        return

    if not st.session_state.get("admin_authenticated", False):
        with st.form("admin_login_form"):
            entered_password = st.text_input(
                "Admin Password",
                type="password",
                placeholder="Enter ADMIN_PASSWORD",
            )
            unlock = st.form_submit_button("Unlock Review Queue", type="primary")
        if unlock:
            if hmac.compare_digest(entered_password, admin_password):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        return

    hf_token = get_config_value("HF_TOKEN")
    hf_repo = get_config_value("HF_DATASET_REPO", DEFAULT_HF_DATASET_REPO)
    hf_sync_enabled = is_configured_secret(hf_token) and is_configured_secret(hf_repo)

    header_col, logout_col = st.columns([4, 1])
    with header_col:
        if hf_sync_enabled:
            st.success(f"Hugging Face sync enabled: `{hf_repo}`")
        else:
            st.info(
                "Local-only mode: `HF_TOKEN` is not set in `.env`. "
                "Approved items will be saved locally to `approved/` without uploading to Hugging Face."
            )
    with logout_col:
        if st.button("Log out", width="stretch"):
            st.session_state["admin_authenticated"] = False
            st.rerun()

    if st.session_state.get("admin_feedback"):
        level, msg = st.session_state.pop("admin_feedback")
        if level == "success":
            st.success(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    pending_df = load_metadata_df(PENDING_METADATA_CSV)
    if pending_df.empty:
        st.info("No images are currently waiting in `pending_review/`.")
        return

    crop_mask = pending_df["parent_image_id"].astype(str).str.strip().ne("")
    crop_count = int(crop_mask.sum())
    scene_count = len(pending_df) - crop_count

    queue_filter = st.radio(
        "Queue view",
        options=[
            f"All ({len(pending_df)})",
            f"AI-Cropped Items ({crop_count})",
            f"Raw Scenes ({scene_count})",
        ],
        horizontal=True,
    )

    if queue_filter.startswith("AI-Cropped"):
        filtered_df = pending_df[crop_mask].reset_index(drop=True)
    elif queue_filter.startswith("Raw Scenes"):
        filtered_df = pending_df[~crop_mask].reset_index(drop=True)
    else:
        filtered_df = pending_df.reset_index(drop=True)

    if filtered_df.empty:
        st.info("No pending items match the selected filter.")
        return

    row = filtered_df.iloc[0]
    image_id = row["image_id"]
    safe_name = safe_image_name(row["file_name"])
    img_path = resolve_pending_image_path(row, pending_dir=PENDING_DIR)
    is_crop = is_ai_crop_row(row)

    item_kind = "AI-Cropped Item" if is_crop else "Uncropped Raw Scene"
    st.caption(
        f"Showing item **1 of {len(filtered_df)}** in this view · Type: **{item_kind}**"
    )

    img_col, meta_col = st.columns([3, 2])
    with img_col:
        if img_path is not None and img_path.exists():
            st.image(str(img_path), caption=safe_name, width="stretch")
        else:
            st.error(f"Image file `{safe_name}` was not found in `pending_review/`.")

    with meta_col:
        st.markdown(f"**Image ID:** `{image_id}`")
        st.markdown(f"**Source:** `{row['source']}`")
        st.markdown(f"**Location:** {row['location'] or '—'}")
        st.markdown(f"**Timestamp (UTC):** `{row['timestamp']}`")
        st.markdown(
            f"**CC BY 4.0:** `{row['cc_by_4_consent']}` | "
            f"**EXIF Stripped:** `{row['exif_stripped']}` | "
            f"**Max Edge:** `{row['max_dimension_px']}px`"
        )

        if is_crop:
            st.markdown(f"**Parent Scene:** `{row['parent_image_id']}`")
            st.markdown(f"**AI Confidence:** `{format_confidence(row['ai_confidence'])}`")
            if row["bbox"]:
                st.markdown(f"**BBox:** `{row['bbox']}`")
        else:
            st.caption(
                "Tip: Tick all visible V1 waste classes below to approve this clustered scene, "
                "or send it unlabeled to HF `raw_images/`."
            )

        existing_present = parse_present_classes(
            row.get("present_classes", ""),
            fallback_material_class=str(row.get("material_class", "")).strip(),
        )
        row_class_confs = parse_class_confidences(row.get("class_confidences", ""))
        spam_count = _safe_int(row.get("spam_flags", 0))
        if spam_count > 0:
            st.warning(f"Community spam flags: `{spam_count}`")

        st.markdown("**Visible Waste Categories (Multi-Label Checklist):**")
        admin_checked_classes: list[str] = []
        for cls in V1_CLASSES:
            conf_str = f" (AI: {row_class_confs[cls] * 100:.0f}%)" if cls in row_class_confs else ""
            if st.checkbox(
                f"{cls}{conf_str}",
                value=(cls in existing_present),
                key=f"admin_chk_{image_id}_{cls}",
            ):
                admin_checked_classes.append(cls)

        edited_class = summarize_material_class(admin_checked_classes)
        st.markdown(f"**Derived `material_class`:** `{edited_class}`")

        edited_item_name = st.text_input(
            "Item Name (optional)",
            value=row["item_name"],
            max_chars=120,
            placeholder="e.g., chips_packet, plastic_water_bottle",
            key=f"review_item_name_{image_id}",
        )
        current_animal = str(row["animal_visit"]).strip().lower() == "true"
        edited_animal = st.checkbox(
            "Animal_Visit flag",
            value=current_animal,
            key=f"review_animal_{image_id}",
        )

        is_unlabeled = edited_class == UNLABELED_CLASS
        if is_unlabeled:
            if is_crop:
                st.warning("Tick at least one V1 material class before approving (cannot approve `Unlabeled`).")
            else:
                st.info(
                    "Raw scene is `Unlabeled`: send it straight to **HF `raw_images/`** below, "
                    "or tick one or more V1 classes above to approve into the labeled dataset."
                )

        upload_raw_clicked = False
        if not is_crop:
            upload_raw_clicked = st.button(
                "Upload to HF raw_images/",
                type="primary" if is_unlabeled else "secondary",
                width="stretch",
                help=(
                    "Keep unlabeled and send this reviewed raw scene to raw_images/ on "
                    "Hugging Face (separate from the clean labeled metadata.csv)."
                ),
                key=f"upload_raw_{image_id}",
            )

        approve_col, reject_col = st.columns(2)
        with approve_col:
            approve_clicked = st.button(
                "Approve",
                type="primary" if not is_unlabeled else "secondary",
                disabled=is_unlabeled,
                width="stretch",
                key=f"approve_{image_id}",
            )
        with reject_col:
            reject_clicked = st.button(
                "Reject",
                width="stretch",
                key=f"reject_{image_id}",
            )

    if upload_raw_clicked:
        ok, message = upload_raw_scene_to_hf_raw_images(
            image_id=image_id,
            hf_token=hf_token,
            hf_repo=hf_repo,
        )
        level = "success" if ok and "failed" not in message.lower() else ("warning" if ok else "error")
        st.session_state["admin_feedback"] = (level, message)
        st.rerun()

    if approve_clicked:
        scene_type_val = "clustered_bin" if (not is_crop or len(admin_checked_classes) > 1) else "single_item"
        ok, message = approve_pending_item(
            image_id=image_id,
            updated_material_class=edited_class,
            updated_animal_visit=edited_animal,
            updated_item_name=edited_item_name,
            updated_present_classes=admin_checked_classes,
            updated_scene_type=scene_type_val,
            hf_token=hf_token,
            hf_repo=hf_repo,
        )
        level = "success" if ok and "failed" not in message.lower() else ("warning" if ok else "error")
        st.session_state["admin_feedback"] = (level, message)
        st.rerun()

    if reject_clicked:
        ok, message = reject_pending_item(image_id=image_id)
        st.session_state["admin_feedback"] = ("warning" if ok else "error", message)
        st.rerun()


def render_stats_tab() -> None:
    """Render Tab 3: Summary metrics and bar charts for approved dataset records."""
    st.subheader("Approved Dataset Statistics")

    approved_df = load_metadata_df(APPROVED_METADATA_CSV)
    pending_df = load_metadata_df(PENDING_METADATA_CSV)

    total_approved = len(approved_df)
    bin_count = int((approved_df["source"] == "bin_in_situ").sum()) if total_approved else 0
    community_count = int((approved_df["source"] == "community_upload").sum()) if total_approved else 0
    animal_count = (
        int(approved_df["animal_visit"].astype(str).str.lower().eq("true").sum())
        if total_approved
        else 0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Approved", total_approved)
    m2.metric("In-Situ Bin (`bin_in_situ`)", bin_count)
    m3.metric("Community (`community_upload`)", community_count)
    m4.metric("Pending Review", len(pending_df))

    if approved_df.empty:
        st.info(
            "No approved images found in `approved/metadata.csv` yet. "
            "Upload photos in **Contribute Data**, optionally run `pipeline/auto_crop_label.py`, "
            "and approve them in **Admin Review** to populate charts."
        )
        return

    clustered_count = int((approved_df["scene_type"] == "clustered_bin").sum()) if total_approved else 0
    st.caption(
        f"Animal visit captures: **{animal_count}** · "
        f"Clustered multi-label scenes (`clustered_bin`): **{clustered_count}**"
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Approved Category Tags by Material Class")
        class_counts = compute_category_counts(approved_df)
        class_df = (
            class_counts.reindex(V1_CLASSES, fill_value=0)
            .rename_axis("Material Class")
            .reset_index(name="Tagged Occurrences")
            .set_index("Material Class")
        )
        st.bar_chart(class_df)

    with chart_col2:
        st.markdown("#### Approved Images by Source")
        source_counts = approved_df["source"].value_counts()
        all_sources = list(dict.fromkeys(ALLOWED_SOURCES + source_counts.index.tolist()))
        source_df = (
            source_counts.reindex(all_sources, fill_value=0)
            .rename_axis("Source")
            .reset_index(name="Images")
            .set_index("Source")
        )
        st.bar_chart(source_df)

    with st.expander("Recent Approved Records"):
        display_cols = [
            "image_id",
            "source",
            "scene_type",
            "material_class",
            "present_classes",
            "review_status",
            "location",
            "timestamp",
        ]
        st.dataframe(
            approved_df[display_cols].tail(25).iloc[::-1],
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# App entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Botswana Waste Dataset Portal",
        page_icon="♻️",
        layout="centered",
    )

    st.title("Botswana Waste Dataset")
    st.caption(
        "Open-source local waste image collection & review portal (CC BY 4.0) · "
        f"[Hugging Face Dataset](https://huggingface.co/datasets/{DEFAULT_HF_DATASET_REPO})"
    )

    tab_contribute, tab_verify, tab_admin, tab_stats = st.tabs(
        ["Contribute Data", "Community Verify", "Admin Review", "Dataset Stats"]
    )

    with tab_contribute:
        render_contribute_tab()

    with tab_verify:
        render_community_verify_tab()

    with tab_admin:
        render_admin_tab()

    with tab_stats:
        render_stats_tab()


if __name__ == "__main__":
    main()
