"""Botswana Waste Dataset — Streamlit Community Upload, Admin Review & Stats Portal."""

from __future__ import annotations

import hmac
import io
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import HfApi
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Paths, schema constants, and configuration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

PENDING_DIR = REPO_ROOT / "pending_review"
PENDING_IMAGES_DIR = PENDING_DIR / "images"
PENDING_METADATA_CSV = PENDING_DIR / "metadata.csv"

APPROVED_DIR = REPO_ROOT / "approved"
APPROVED_IMAGES_DIR = APPROVED_DIR / "images"
APPROVED_METADATA_CSV = APPROVED_DIR / "metadata.csv"

DEFAULT_HF_DATASET_REPO = "Nyasha7ngorima/Botswana-Waste-Dataset"
MAX_IMAGE_DIM = 1280

V1_CLASSES = [
    "PET",
    "HDPE",
    "Metal",
    "Paper_Cardboard",
    "Glass",
    "Organic",
    "Other",
]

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
        # Apply EXIF orientation before dropping all EXIF metadata
        oriented = ImageOps.exif_transpose(img)

        # Composite transparent images cleanly over white before converting to RGB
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
# CSV & local storage helpers
# ---------------------------------------------------------------------------
def safe_image_name(file_name: str) -> str:
    """Restrict image filenames to a single path segment."""
    return Path(file_name).name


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
    normalized = {col: ("" if row.get(col) is None else str(row.get(col))) for col in METADATA_COLUMNS}
    updated = pd.concat([df, pd.DataFrame([normalized])], ignore_index=True)
    save_metadata_df(updated, csv_path)
    return updated


def save_pending_submission(
    raw_bytes: bytes,
    material_class: str,
    location: str,
    notes: str,
    animal_visit: bool,
    cc_by_4_consent: bool,
    pending_dir: Path = PENDING_DIR,
) -> dict[str, Any]:
    """Scrub, resize, and quarantine a community upload strictly under pending_review/."""
    if not cc_by_4_consent:
        raise ValueError("Explicit CC BY 4.0 consent is required.")

    clean_bytes, longest_edge = scrub_and_resize_image(raw_bytes, max_dim=MAX_IMAGE_DIM)

    now_utc = datetime.now(timezone.utc)
    image_id = f"cu_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    file_name = f"{image_id}.jpg"

    images_dir = pending_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / file_name).write_bytes(clean_bytes)

    row: dict[str, Any] = {
        "image_id": image_id,
        "file_name": file_name,
        "source": "community_upload",
        "material_class": material_class,
        "animal_visit": bool(animal_visit),
        "mass_min_g": "",
        "mass_max_g": "",
        "mass_estimation_method": "none",
        "location": location.strip() or "Gaborone",
        "timestamp": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cc_by_4_consent": True,
        "review_status": "pending_review",
        "exif_stripped": True,
        "max_dimension_px": longest_edge,
        "notes": notes.strip(),
    }

    append_metadata_row(row, pending_dir / "metadata.csv")
    return row


def approve_pending_item(
    image_id: str,
    updated_material_class: str,
    updated_animal_visit: bool,
    pending_dir: Path = PENDING_DIR,
    approved_dir: Path = APPROVED_DIR,
    hf_token: str = "",
    hf_repo: str = "",
) -> tuple[bool, str]:
    """Move a reviewed item from pending_review/ to approved/ and optionally sync to HF."""
    pending_csv = pending_dir / "metadata.csv"
    approved_csv = approved_dir / "metadata.csv"

    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return False, f"Pending item '{image_id}' was not found."

    idx = matches[0]
    row = pending_df.loc[idx].to_dict()
    safe_name = safe_image_name(row["file_name"])

    src_img = pending_dir / "images" / safe_name
    dst_images_dir = approved_dir / "images"
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    dst_img = dst_images_dir / safe_name

    if not src_img.exists():
        return False, f"Pending image file '{safe_name}' is missing on disk."

    shutil.move(str(src_img), str(dst_img))

    row["material_class"] = updated_material_class
    row["animal_visit"] = str(bool(updated_animal_visit))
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
                f"Approved '{safe_name}' locally in approved/, but Hugging Face upload failed: {type(exc).__name__}: {exc}",
            )

    return (
        True,
        f"Approved '{safe_name}' and saved locally to approved/. (Local mode: set HF_TOKEN and HF_DATASET_REPO in .env to enable Hugging Face sync.)",
    )


def reject_pending_item(
    image_id: str,
    pending_dir: Path = PENDING_DIR,
) -> tuple[bool, str]:
    """Delete a pending image and remove its row from pending_review/metadata.csv."""
    pending_csv = pending_dir / "metadata.csv"
    pending_df = load_metadata_df(pending_csv)
    matches = pending_df.index[pending_df["image_id"] == image_id].tolist()
    if not matches:
        return False, f"Pending item '{image_id}' was not found."

    idx = matches[0]
    safe_name = safe_image_name(pending_df.loc[idx, "file_name"])
    img_path = pending_dir / "images" / safe_name
    if img_path.exists():
        img_path.unlink()

    remaining_df = pending_df.drop(index=idx).reset_index(drop=True)
    save_metadata_df(remaining_df, pending_csv)
    return True, f"Rejected and removed '{safe_name}' from pending_review/."


# ---------------------------------------------------------------------------
# UI Tabs
# ---------------------------------------------------------------------------
def render_contribute_tab() -> None:
    """Render Tab 1: Mobile-friendly community image upload form."""
    st.subheader("Contribute a Waste Photo")
    st.caption(
        "Help build Botswana's first open-source waste image dataset (CC BY 4.0). "
        "All uploads have EXIF/GPS metadata stripped, are resized to <= 1280px, and "
        "enter a local admin review queue before publication."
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
    uploaded_file = st.file_uploader(
        "Or upload a photo from your device",
        type=["jpg", "jpeg", "png"],
        key=f"file_uploader_{nonce}",
    )

    selected_file = camera_file if camera_file is not None else uploaded_file
    if camera_file is not None and uploaded_file is not None:
        st.info("Both camera and file inputs are set — using the camera photo.")
    if selected_file is not None:
        st.image(selected_file, caption="Selected photo preview", width="stretch")

    with st.form(key=f"contribute_form_{nonce}"):
        material_class = st.selectbox(
            "Waste Material Class (V1)",
            options=V1_CLASSES,
            index=0,
        )
        location = st.text_input(
            "City / Area",
            value="Gaborone",
            max_chars=120,
            help="Coarse area only (e.g., Gaborone - Main Mall). Never enter personal addresses.",
        )
        notes = st.text_input(
            "Brand / Notes (optional)",
            value="",
            max_chars=500,
            placeholder="e.g., 500ml water bottle, crushed can, local packaging brand",
        )
        animal_visit = st.checkbox(
            "Animal present in photo (Animal_Visit flag)",
            value=False,
        )
        cc_by_4_consent = st.checkbox(
            "I confirm I own this photo and consent to release it publicly under the CC BY 4.0 license.",
            value=False,
        )

        submitted = st.form_submit_button(
            "Submit to Review Queue",
            type="primary",
            width="stretch",
        )

    if submitted:
        if selected_file is None:
            st.error("Please take a photo or upload a JPG/PNG image before submitting.")
            return
        if not cc_by_4_consent:
            st.error("Submission blocked: you must check the CC BY 4.0 consent box.")
            return

        try:
            row = save_pending_submission(
                raw_bytes=selected_file.getvalue(),
                material_class=material_class,
                location=location,
                notes=notes,
                animal_visit=animal_visit,
                cc_by_4_consent=cc_by_4_consent,
            )
        except Exception as exc:
            st.error(f"Could not process image: {type(exc).__name__}: {exc}")
            return

        st.session_state["contrib_nonce"] = nonce + 1
        st.session_state["contrib_success"] = (
            f"Thank you! Saved `{row['file_name']}` (EXIF stripped, max edge {row['max_dimension_px']}px) "
            "to the local `pending_review/` queue for admin review."
        )
        st.rerun()


def render_admin_tab() -> None:
    """Render Tab 2: Password-protected admin moderation queue."""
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

    st.caption(f"Pending review queue: **{len(pending_df)}** item(s) remaining — showing item 1 of {len(pending_df)}.")

    row = pending_df.iloc[0]
    image_id = row["image_id"]
    safe_name = safe_image_name(row["file_name"])
    img_path = PENDING_IMAGES_DIR / safe_name

    img_col, meta_col = st.columns([3, 2])
    with img_col:
        if img_path.exists():
            st.image(str(img_path), caption=safe_name, width="stretch")
        else:
            st.error(f"Image file missing at `pending_review/images/{safe_name}`.")

    with meta_col:
        st.markdown(f"**Image ID:** `{image_id}`")
        st.markdown(f"**Source:** `{row['source']}`")
        st.markdown(f"**Location:** {row['location'] or '—'}")
        st.markdown(f"**Timestamp (UTC):** `{row['timestamp']}`")
        st.markdown(f"**CC BY 4.0 Consent:** `{row['cc_by_4_consent']}`")
        st.markdown(
            f"**EXIF Stripped:** `{row['exif_stripped']}` | **Max Edge:** `{row['max_dimension_px']}px`"
        )
        if row["notes"]:
            st.markdown(f"**Notes:** {row['notes']}")

        current_class = row["material_class"] if row["material_class"] in V1_CLASSES else "Other"
        edited_class = st.selectbox(
            "Material Class (editable)",
            options=V1_CLASSES,
            index=V1_CLASSES.index(current_class),
            key=f"review_class_{image_id}",
        )
        current_animal = str(row["animal_visit"]).strip().lower() == "true"
        edited_animal = st.checkbox(
            "Animal_Visit flag",
            value=current_animal,
            key=f"review_animal_{image_id}",
        )

        approve_col, reject_col = st.columns(2)
        with approve_col:
            approve_clicked = st.button(
                "Approve",
                type="primary",
                width="stretch",
                key=f"approve_{image_id}",
            )
        with reject_col:
            reject_clicked = st.button(
                "Reject",
                width="stretch",
                key=f"reject_{image_id}",
            )

    if approve_clicked:
        ok, message = approve_pending_item(
            image_id=image_id,
            updated_material_class=edited_class,
            updated_animal_visit=edited_animal,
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
            "Submit photos in **Contribute Data** and approve them in **Admin Review** to populate charts."
        )
        return

    st.caption(f"Animal visit captures flagged in approved dataset: **{animal_count}**")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Approved Images by Material Class")
        class_counts = approved_df["material_class"].value_counts()
        all_classes = list(dict.fromkeys(V1_CLASSES + class_counts.index.tolist()))
        class_df = (
            class_counts.reindex(all_classes, fill_value=0)
            .rename_axis("Material Class")
            .reset_index(name="Images")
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
            "material_class",
            "animal_visit",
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

    tab_contribute, tab_admin, tab_stats = st.tabs(
        ["Contribute Data", "Admin Review", "Dataset Stats"]
    )

    with tab_contribute:
        render_contribute_tab()

    with tab_admin:
        render_admin_tab()

    with tab_stats:
        render_stats_tab()


if __name__ == "__main__":
    main()
