"""Generate a publication-ready Hugging Face Dataset Card (docs/HF_DATASET_CARD.md).

Reads ``data/metadata_schema.json`` and ``data/botswana_packaging_weights.json``
so the generated card stays synchronized with the repository schema and mass
estimation lookup table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCHEMA_PATH = REPO_ROOT / "data" / "metadata_schema.json"
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "data" / "botswana_packaging_weights.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "HF_DATASET_CARD.md"
HF_DATASET_ID = "Nyasha7ngorima/Botswana-Waste-Dataset"


def _format_type(prop: dict[str, Any]) -> str:
    raw_type = prop.get("type", "any")
    if isinstance(raw_type, list):
        return " | ".join(str(t) for t in raw_type)
    return str(raw_type)


def build_dataset_card_markdown(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
) -> str:
    """Build complete Hugging Face Dataset Card Markdown with YAML frontmatter."""
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    weights_payload = json.loads(weights_path.read_text(encoding="utf-8"))
    weight_items: dict[str, dict[str, Any]] = weights_payload.get("items", {})

    required_fields = set(schema.get("required", []))
    properties: dict[str, dict[str, Any]] = schema.get("properties", {})

    schema_rows: list[str] = []
    for field_name, prop in properties.items():
        req_str = "Yes" if field_name in required_fields else "No"
        type_str = _format_type(prop)
        desc = str(prop.get("description", "")).replace("|", "\\|").replace("\n", " ")
        schema_rows.append(f"| `{field_name}` | `{type_str}` | {req_str} | {desc} |")

    weight_rows: list[str] = []
    for item_key, info in weight_items.items():
        weight_rows.append(
            f"| `{item_key}` | `{info['material_class']}` | "
            f"{info['mass_min_g']:.1f}–{info['mass_max_g']:.1f} g | {info.get('notes', '')} |"
        )

    card = f"""---
license: cc-by-4.0
pretty_name: Botswana Waste Dataset
language:
- en
task_categories:
- image-classification
- object-detection
tags:
- waste-classification
- recycling
- computer-vision
- botswana
- southern-africa
- sustainability
- edge-ai
size_categories:
- n<1K
---

# Botswana Waste Dataset

**Botswana's first open-source waste image dataset (`CC BY 4.0`)** built to evaluate and improve real-world waste classification and mass-range estimation in Southern Africa.

- **Hugging Face Dataset:** [`{HF_DATASET_ID}`](https://huggingface.co/datasets/{HF_DATASET_ID})
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)

## 1. Project Mission & Benchmark Framing

Computer vision models trained on Western waste datasets (such as TrashNet) frequently misclassify Southern African packaging, crushed multi-layer snack packets, local beverage containers, and outdoor bin lighting.

In this project, the **smart bin lid (with a calibrated 45° mirror chamber) is the collection instrument**, while the **open-source local dataset and local-vs-imported model benchmark** are the primary scientific and engineering contribution.

## 2. V1 Waste Classes

The dataset uses 7 practical local waste classes plus an `animal_visit` flag (avoiding empty clinical/hazardous classes in V1):

| Class | Scope & Local Examples |
| --- | --- |
| `PET` | Clear/tinted beverage bottles (330 ml, 500 ml, 1 L, 2 L), clear trays |
| `HDPE` | Opaque 2 L milk jugs, detergent bottles, thick shopping bags, bottle caps |
| `Metal` | Aluminium beverage cans (330 ml, 440 ml), tin food cans, foil trays |
| `Paper_Cardboard` | 1 L UHT/juice cartons, corrugated boxes, paper cups/bags, newspapers |
| `Glass` | 330 ml beverage bottles, jars, intact/broken glass containers |
| `Organic` | Food scraps, fruit peels, leaves, biodegradable waste |
| `Other` | Multi-layer foil chips packets, styrofoam containers, textiles, unidentifiable items |
| `animal_visit` *(boolean flag)* | Flags captures triggered by or containing animals (birds, rodents, dogs, monkeys) |

## 3. Dataset Structure, Scene Types & Strict Source Separation

Every dataset record carries a mandatory `source` field enforcing strict provenance separation, paired with `scene_type` and multi-label `present_classes` support:

1. **`bin_in_situ` (`scene_type="single_item"`):** Motion-triggered burst captures (sharpest frame via Laplacian variance) taken inside the calibrated 45° mirror bin chamber for single-item classification, mass-range estimation, and the held-out in-situ benchmark.
2. **`community_upload` (`scene_type="clustered_bin"`):** Publicly contributed waste photos submitted via the Streamlit web portal. Messy multi-item bin photos are tagged at the **scene level** using a multi-label V1 checklist (`present_classes` + per-class `class_confidences`) without fragile cropping; scenes with multiple visible waste categories record `material_class="Multi_Class"` alongside the full `present_classes` array.

**Repository layout on Hugging Face:**
- `data/images/` + root `metadata.csv`: Promoted dataset records (`approved`, `auto_approved`, or `community_verified`), supporting both single-item `bin_in_situ` images and multi-label `clustered_bin` scenes.
- `raw_images/` + `raw_images/metadata.csv`: Reviewed, EXIF-scrubbed unlabeled scenes (`material_class="Unlabeled"`) stored separately from the labeled dataset.

**Hard benchmark & modeling rules:**
- `community_upload` images are **never** mixed into the 45° mirror mass-estimation pipeline.
- `community_upload` images are **never** included in the held-out `bin_in_situ` benchmark test split.

## 4. Metadata Schema (`data/metadata_schema.json`)

| Field | Type | Required | Description |
| --- | --- | :---: | --- |
{chr(10).join(schema_rows)}

## 5. Range-Based Mass Estimation Policy

Mass estimates are **always reported as a range** (`mass_min_g`, `mass_max_g`) — never a single exact mass value:

1. **Lookup table first (`lookup_table`):** Known Botswana packaging types resolve to empirically weighed empty mass ranges (`data/botswana_packaging_weights.json`).
2. **45° mirror geometric fallback (`mirror_volume`, `bin_in_situ` only):** Unknown items captured inside the mirror bin chamber combine front + 45°-mirror side bounding boxes, calibration scale (`px_per_cm`), and material bulk density ranges to output `(mass_min_g, mass_max_g)`.

### Weighed Botswana Packaging Lookup Table (V1)

| Item Key | V1 Class | Empty Mass Range | Notes |
| --- | --- | :---: | --- |
{chr(10).join(weight_rows)}

## 6. Privacy, EXIF Scrubbing & Moderation Protocol

- **EXIF/GPS scrubbing:** Every uploaded and captured image has orientation normalized and all EXIF/GPS/XMP/IPTC metadata stripped by rebuilding clean RGB pixel buffers before saving as JPEG.
- **Resolution cap:** All saved images are resized so the longest edge is `<= 1280px`.
- **Coarse location only:** Only coarse city/area strings (e.g., `"Gaborone"`) are stored; precise GPS coordinates are never collected.
- **Quarantine before publication:** All public uploads stage in a local/private `pending_review/` queue and require explicit **CC BY 4.0 consent** and human admin approval before entering the public dataset.

## 7. License & Citation

This dataset is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

```bibtex
@dataset{{botswana_waste_dataset_2026,
  title     = {{Botswana Waste Dataset}},
  author    = {{Ngorima, Nyasha and Contributors}},
  year      = {{2026}},
  publisher = {{Hugging Face}},
  url       = {{https://huggingface.co/datasets/{HF_DATASET_ID}}},
  license   = {{CC-BY-4.0}}
}}
```
"""
    return card


def write_dataset_card(
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Generate and write docs/HF_DATASET_CARD.md."""
    content = build_dataset_card_markdown(schema_path=schema_path, weights_path=weights_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate publication-ready Hugging Face Dataset Card (docs/HF_DATASET_CARD.md)."
    )
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = write_dataset_card(
        schema_path=args.schema,
        weights_path=args.weights,
        output_path=args.output,
    )
    print(f"Generated Hugging Face Dataset Card -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
