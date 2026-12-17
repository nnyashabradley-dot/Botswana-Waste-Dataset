# Botswana Waste Dataset — Build Log

Chronological log of software pipeline, dataset architecture, CAD, and hardware integration milestones.

---

## 2026-12-16 — Repository Scaffolding & Governance Setup

- Initialized repository directory layout matching project specifications (`cad/blender`, `cad/cut_sheets`, `capture_app`, `pipeline`, `web_app`, `data/sample_images`, `docs`).
- Added `.gitignore` to keep `.env`, `.venv/`, `data/raw/`, `pending_review/`, `approved/`, `raw_images/`, large model weights (`*.pt`, `*.tflite`, etc.), and bulk images outside `data/sample_images/` out of Git.
- Created `.env.example` with placeholders for `HF_TOKEN`, `HF_DATASET_REPO`, optional `HF_STAGING_REPO`, and `ADMIN_PASSWORD`.
- Authored V1 dataset schema in [`data/metadata_schema.json`](../data/metadata_schema.json) enforcing `bin_in_situ` vs. `community_upload` separation, V1 classes, mass-range fields, and CC BY 4.0 consent.
- Installed local Git `pre-commit` hook blocking `.env` files, hardcoded Hugging Face tokens (`hf_*`), and image files larger than 2 MB.

## 2026-12-16 — Web Upload Portal, Multi-Photo Raw Scenes & HF `raw_images/` Sync

- Built 3-tab Streamlit portal in [`web_app/app.py`](../web_app/app.py) (`Contribute Data`, `Admin Review`, `Dataset Stats`) with Pillow EXIF/GPS stripping, `<= 1280px` resizing, mandatory CC BY 4.0 consent, and `ADMIN_PASSWORD`-gated moderation.
- Simplified public contributions to effortless multi-photo uploads (`st.camera_input()` + `st.file_uploader(..., accept_multiple_files=True)`) saving `"Unlabeled"` scrubbed scenes into `pending_review/raw_scenes/`.
- Added [`pipeline/auto_crop_label.py`](../pipeline/auto_crop_label.py) with pluggable open-vocabulary backends (`dry_run`, `yolo_world`, `hf_zero_shot`) and updated [`data/metadata_schema.json`](../data/metadata_schema.json) with `parent_image_id`, `item_name`, `bbox`, `ai_confidence`, and an approval guard rejecting `"Unlabeled"`.
- Added [`pipeline/upload_raw_images.py`](../pipeline/upload_raw_images.py) (`--dry-run` + `HfApi().upload_folder`) and an Admin Review **"Upload to HF raw_images/"** button; uploaded the first 6 scrubbed raw scenes + `raw_images/metadata.csv` to [`Nyasha7ngorima/Botswana-Waste-Dataset`](https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset).

## 2026-12-16 — Milestones 0–3: Bin Capture, Mass Estimation, Benchmark & Cloud Readiness

- **Milestone 0 (Rules & Raw Scene Sync):** Added Autopilot Mode governance clause to [`GEMINI.md`](../GEMINI.md) and verified idempotent sync of `pending_review/raw_scenes/` to Hugging Face `raw_images/`.
- **Milestone 1 (Hardware Bin Capture & 45° Mirror Mass Estimation):**
  - Built [`capture_app/motion_capture.py`](../capture_app/motion_capture.py) using OpenCV for ROI motion detection, 3-frame burst capture, Laplacian variance sharpness selection, EXIF scrubbing, `<= 1280px` resizing, and `bin_in_situ` logging to `data/raw/bin_captures.csv` (with `--synthetic-test` and `--mock-image` headless modes).
  - Created [`data/botswana_packaging_weights.json`](../data/botswana_packaging_weights.json) (10 common Botswana empty packaging items) and [`pipeline/mass_estimation.py`](../pipeline/mass_estimation.py) implementing lookup-table-first mass ranges with 45°-mirror geometric volume fallback strictly restricted to `bin_in_situ` records.
- **Milestone 2 (Zero-Shot Pre-Labeling & Local-vs-Imported Benchmark):**
  - Built [`pipeline/zero_shot_label.py`](../pipeline/zero_shot_label.py) to pre-label `bin_in_situ` captures with confidence routing (high-confidence → `data/raw/auto_labeled_candidates.csv`, low-confidence → `pending_review/`).
  - Built [`pipeline/train_compare.py`](../pipeline/train_compare.py) evaluating an imported TrashNet-style baseline against a locally trained lightweight classifier on strictly held-out `bin_in_situ` test splits (zero `community_upload` leakage) and generated [`docs/benchmark_report.md`](benchmark_report.md) via `--synthetic-smoke-test`.
- **Milestone 3 (Cloud Staging & Dataset Card):**
  - Added optional private `HF_STAGING_REPO` mirroring in [`web_app/app.py`](../web_app/app.py) to persist pending uploads across ephemeral cloud restarts while strictly refusing to mirror unreviewed photos to the public dataset repo.
  - Built [`pipeline/build_hf_dataset_card.py`](../pipeline/build_hf_dataset_card.py) and generated the publication-ready [`docs/HF_DATASET_CARD.md`](HF_DATASET_CARD.md) with CC BY 4.0 YAML frontmatter, auto-synced schema table, packaging mass ranges, and privacy protocol.

## 2026-12-17 — Autonomous Ingestion, Community Verification & Production Handoff

- **Autonomous Quality-Gated Ingestion:** Built [`pipeline/auto_ingest.py`](../pipeline/auto_ingest.py) (OpenCV Laplacian blur rejection, 64-bit perceptual dHash deduplication, optional detector confidence routing to `raw_images/` and `auto_approved`) and scheduled nightly GitHub Action [`.github/workflows/auto_ingest.yml`](../.github/workflows/auto_ingest.yml) (`00:00 UTC` / `02:00 CAT` + manual `workflow_dispatch`).
- **Community Verification Portal:** Added the public **Community Verify** tab to [`web_app/app.py`](../web_app/app.py) (3 confirming votes auto-promote to `community_verified`; 2 spam flags hide items from public verification) and expanded [`data/metadata_schema.json`](../data/metadata_schema.json) with `auto_approved`, `community_verified`, `image_dhash`, `verification_votes`, and `spam_flags`.
- **Live Hugging Face Dataset Card & Repo Polish:**
  - Published [`docs/HF_DATASET_CARD.md`](HF_DATASET_CARD.md) as `README.md` at the root of [`Nyasha7ngorima/Botswana-Waste-Dataset`](https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset).
  - Generated 6 compressed, EXIF-free documentation thumbnails (`<= 480px`, `18–31 KB` each) in `data/sample_images/` and added a 3-column sample gallery to the root [`README.md`](../README.md).
- **Handoff Status:** The autonomous Streamlit web portal, private `HF_STAGING_REPO` cloud staging workflow, nightly GitHub Actions ingestion pipeline, and live Hugging Face dataset card are all complete, verified (`22/22` pytest tests passing), and live.

## 2026-12-17 — Scene-Level Multi-Label Upgrade (Clustered Bin Checklist Mode)

- **Schema Upgrade:** Extended [`data/metadata_schema.json`](../data/metadata_schema.json) (backward-compatible) with `scene_type` (`clustered_bin` | `single_item`), `present_classes` (V1 multi-label array), `class_confidences` (per-class 0–1 score map), and `material_class="Multi_Class"`.
- **No-Crop Multi-Label Ingestion:** Upgraded [`pipeline/auto_ingest.py`](../pipeline/auto_ingest.py) and [`.github/workflows/auto_ingest.yml`](../.github/workflows/auto_ingest.yml) (`timeout-minutes: 15`, CPU-safe default) to tag `community_upload` scenes across all visible V1 classes without cropping, enforcing blur, perceptual `dhash`, and non-empty waste-presence gates while auto-promoting high-confidence scenes (`review_status="auto_approved"`) and routing borderline checklists to Community Verify. Kept all `bin_in_situ` single-item pipelines untouched.
- **Multi-Label Checklist Web App:** Upgraded [`web_app/app.py`](../web_app/app.py) so **Community Verify** renders pre-ticked 7-class checkboxes with **Confirm Checklist** (3 matching confirmations auto-promote as `community_verified`) and **Flag Spam** (2+ flags hide item), **Admin Review** supports editing the multi-label checklist before approving, and **Dataset Stats** explodes `present_classes` across multi-label rows.
- **Live HF Dataset Card Sync:** Updated [`pipeline/build_hf_dataset_card.py`](../pipeline/build_hf_dataset_card.py), regenerated [`docs/HF_DATASET_CARD.md`](HF_DATASET_CARD.md) documenting `clustered_bin` multi-label metadata alongside `bin_in_situ` single-item records, and published the updated card as `README.md` to `Nyasha7ngorima/Botswana-Waste-Dataset`.

### Completed & Upcoming Milestones

- [x] **Web Portal (`web_app/`):** Effortless multi-photo upload, EXIF scrubbing, private cloud staging (`HF_STAGING_REPO`), public **Community Verify** (3-vote promotion / 2-flag spam hiding), admin review (`raw_images/` + labeled approval), and dataset stats dashboard.
- [x] **Autonomous Ingestion (`.github/workflows/auto_ingest.yml` + `pipeline/auto_ingest.py`):** Nightly blur + perceptual dHash + confidence-routed promotion from private staging to public Hugging Face dataset.
- [x] **Capture App (`capture_app/`):** Motion-triggered 3-frame burst capture with Laplacian sharpness selection and `bin_in_situ` logging.
- [x] **Pipeline (`pipeline/`):** Auto-crop/label, raw scenes HF uploader, weighed + 45°-mirror mass range estimation, zero-shot confidence routing, local-vs-imported benchmark, and live HF dataset card (`README.md`).
- [ ] **CAD (`cad/`):** Blender v1 bin-lid + 45° mirror chamber model and dimensioned orthographic cut sheets for hardware partner fabrication.
- [ ] **Field Deployment & Real Benchmark:** Deploy physical bin lid in Gaborone, collect real `bin_in_situ` ground truth, and re-run `pipeline/train_compare.py` with TFLite edge export.
