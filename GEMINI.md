# Botswana Waste Dataset — Workspace Instructions

## Project Mission
Build Botswana's first open-source waste image dataset (CC BY 4.0) and an associated software pipeline.
- **Public Hugging Face Dataset Repo:** `https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset` (`Nyasha7ngorima/Botswana-Waste-Dataset`)
- **Core framing:** The hardware bin lid is the collection instrument; the dataset and local-vs-imported model benchmark are the primary contribution.
- **My role:** Software pipeline, dataset architecture, web upload/review portal, and Blender CAD. A hardware partner handles physical fabrication.

## Target Repository Structure
Keep the repository organized as follows:
- `cad/blender/` — Blender `.blend` files (v1 and as-built)
- `cad/cut_sheets/` — Dimensioned orthographic PDFs for hardware fabrication
- `capture_app/` — Motion-triggered burst capture and local logging scripts
- `pipeline/` — Zero-shot pre-labeling, TrashNet vs. local TFLite training/comparison, and mass estimation (lookup table + 45° mirror volume)
- `web_app/` — Streamlit dashboard, public community image upload portal, and password-protected admin review queue
- `data/` — `metadata_schema.json` and 10–20 tiny sample images for docs only
- `docs/` — `labeling_guide.md` and `build_log.md`

## Hard Constraints & Data Rules
1. **No large image dumps in Git:** NEVER commit bulk `.jpg`/`.png` dataset images or large model weights to GitHub. Store full datasets in Hugging Face Datasets via `huggingface_hub`, and keep `data/raw/` and `*.jpg` (outside `data/sample_images/`) in `.gitignore`.
2. **Strict source separation:** Every dataset row MUST include a `source` field set to either `bin_in_situ` (captured inside the 45° mirror bin chamber) or `community_upload` (submitted via the web app). Never mix `community_upload` images into the mirror mass-estimation pipeline or the held-out in-situ benchmark test set.
3. **Quarantine public uploads:** Community uploads from `web_app/` must ALWAYS write to a `pending_review/` staging location first. Never write unreviewed public uploads directly to the production dataset.
4. **Privacy & EXIF scrubbing:** All uploaded images must have EXIF/GPS metadata stripped and be resized to a max dimension of 1280px before saving. Require explicit CC BY 4.0 consent on the upload form.
5. **Mass estimation reporting:** Always output mass estimates as a range (`mass_min_g`, `mass_max_g`)—never a single exact number. Use the weighed lookup table first for known packaging, falling back to mirror-based volume estimation.
6. **V1 Waste Classes:** Default to practical local classes (`PET`, `HDPE`, `Metal`, `Paper_Cardboard`, `Glass`, `Organic`, `Other`, plus `Animal_Visit` flag). Do not add empty clinical/hazardous classes unless explicitly requested.

## Engineering & Safety Rules
- **Plan before coding:** For any multi-file change, propose a short plan first and wait for approval.
- **Autopilot Mode:** Whenever a user prompt begins with `AUTOPILOT MODE`, override the wait-for-approval pause and execute all requested milestones sequentially without stopping for intermediate confirmation, while still running verification checks and respecting all data, secret, and Git safety constraints.
- **Virtual environments:** Always use a local `.venv` (via `uv` or `python -m venv`) when installing Python packages. Keep `requirements.txt` updated.
- **Secrets:** Never hardcode or print Hugging Face tokens, passwords, or API keys. Read them from `.env` (locally) or environment secrets (in Hugging Face Spaces), and verify `.env` is in `.gitignore`.
- **Git safety:** Never run `git push --force`, `git reset --hard`, or delete data directories without explicit confirmation.
- **Verification:** After editing code, run a lightweight check (e.g., `pytest`, `python -m py_compile`, or launching `streamlit run web_app/app.py`) and report the actual output.