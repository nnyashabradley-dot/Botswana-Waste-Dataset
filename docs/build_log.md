# Botswana Waste Dataset — Build Log

Chronological log of software pipeline, dataset architecture, CAD, and hardware integration milestones.

---

## 2026-12-16 — Repository Scaffolding & Governance Setup

- Initialized repository directory layout matching project specifications (`cad/blender`, `cad/cut_sheets`, `capture_app`, `pipeline`, `web_app`, `data/sample_images`, `docs`).
- Added `.gitignore` to keep `.env`, `.venv/`, `data/raw/`, `pending_review/`, large model weights, and bulk images outside `data/sample_images/` out of Git.
- Created `.env.example` with placeholders for `HF_TOKEN`, `HF_DATASET_REPO`, and `ADMIN_PASSWORD`.
- Authored V1 dataset schema in [`data/metadata_schema.json`](../data/metadata_schema.json) enforcing `bin_in_situ` vs. `community_upload` separation, V1 classes, mass-range fields, and CC BY 4.0 consent.
- Added starter [`docs/labeling_guide.md`](labeling_guide.md) and [`README.md`](../README.md).
- Installed a local Git `pre-commit` hook blocking `.env` files, hardcoded Hugging Face tokens, and image files larger than 2 MB.
- Created local Python virtual environment (`.venv`).

### Upcoming Milestones

- [ ] **CAD (`cad/`):** Blender v1 bin-lid + 45° mirror chamber model and orthographic cut sheets for hardware partner fabrication.
- [ ] **Capture App (`capture_app/`):** Motion-triggered burst capture and local logging script for the bin chamber.
- [ ] **Pipeline (`pipeline/`):** Zero-shot pre-labeling, TrashNet vs. local TFLite benchmark, and lookup-table + 45° mirror mass-range estimation.
- [ ] **Web Portal (`web_app/`):** Streamlit dashboard, EXIF-scrubbed public upload form (`pending_review/`), and password-protected admin review queue.
