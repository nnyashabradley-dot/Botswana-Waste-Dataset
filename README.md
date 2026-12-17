# Botswana Waste Dataset

Botswana's first open-source waste image dataset (**CC BY 4.0**) and accompanying software pipeline.

- **Public Dataset (Hugging Face):** [Nyasha7ngorima/Botswana-Waste-Dataset](https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset)

## Project Mission

Standard waste classification models trained on Western/imported datasets (such as TrashNet) often struggle with local packaging, lighting, and disposal conditions in Southern Africa. This project builds:

1. **An open-source local waste image dataset** grounded in Botswana's real packaging and waste stream (`PET`, `HDPE`, `Metal`, `Paper_Cardboard`, `Glass`, `Organic`, `Other`, plus an `Animal_Visit` flag).
2. **A local-vs-imported model benchmark** comparing imported baselines (e.g., TrashNet) against locally fine-tuned edge models (TFLite).
3. **A calibrated capture & autonomous software pipeline** where the hardware bin lid (with a 45° mirror chamber) serves as the collection instrument, paired with range-based mass estimation, a public upload & community verification portal, and nightly quality-gated Hugging Face ingestion.

## Sample Preview

Tiny EXIF-scrubbed documentation thumbnails (`<= 480px`) from initial Botswana waste captures (full resolution images live on [Hugging Face](https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset)):

| Sample 1 | Sample 2 | Sample 3 |
| :---: | :---: | :---: |
| ![Sample waste scene 1](data/sample_images/sample_01.jpg) | ![Sample waste scene 2](data/sample_images/sample_02.jpg) | ![Sample waste scene 3](data/sample_images/sample_03.jpg) |
| **Sample 4** | **Sample 5** | **Sample 6** |
| ![Sample waste scene 4](data/sample_images/sample_04.jpg) | ![Sample waste scene 5](data/sample_images/sample_05.jpg) | ![Sample waste scene 6](data/sample_images/sample_06.jpg) |

## Repository Structure

```text
.
├── cad/
│   ├── blender/          # Blender .blend files (v1 and as-built)
│   └── cut_sheets/       # Dimensioned orthographic PDFs for hardware fabrication
├── capture_app/          # Motion-triggered burst capture and local logging scripts
├── pipeline/             # Pre-labeling, TrashNet vs. local TFLite training, mass estimation
├── web_app/              # Streamlit dashboard, public upload portal, admin review queue
├── data/
│   ├── metadata_schema.json  # V1 dataset metadata schema
│   └── sample_images/        # 10–20 tiny sample images for documentation only
├── docs/
│   ├── labeling_guide.md     # Annotation rules and V1 class definitions
│   └── build_log.md          # Chronological engineering and fabrication log
├── .env.example          # Environment variable template (never commit .env)
└── requirements.txt      # Python dependencies
```

## Data Governance & Safety Rules

- **No bulk media in Git:** Full image datasets and model weights are hosted on Hugging Face Datasets via `huggingface_hub`. Git tracks code, CAD, docs, schema, and tiny sample images in `data/sample_images/` only.
- **Strict source separation:** Every record sets `source` to either `bin_in_situ` or `community_upload`. Community uploads are never mixed into the 45° mirror mass-estimation pipeline or the held-out in-situ benchmark test set.
- **Quarantine & privacy:** Public uploads always stage in `pending_review/`, have EXIF/GPS metadata stripped, are resized to `<= 1280px`, and require explicit CC BY 4.0 consent before admin approval.
- **Range-based mass estimates:** Mass is always reported as a range (`mass_min_g`, `mass_max_g`), using a weighed local packaging lookup table first and falling back to 45° mirror volume estimation for `bin_in_situ` records.

## Local Setup

1. **Create and activate the virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Configure local environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `HF_TOKEN`, `HF_DATASET_REPO`, and `ADMIN_PASSWORD` in `.env` (ignored by Git).

## License

- **Dataset & Documentation:** Released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
- Contributions via the community upload portal require explicit CC BY 4.0 consent prior to review and publication.
