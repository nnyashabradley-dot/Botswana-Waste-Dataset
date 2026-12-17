---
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

- **Hugging Face Dataset:** [`Nyasha7ngorima/Botswana-Waste-Dataset`](https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset)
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
| `image_id` | `string` | Yes | Unique identifier for the dataset record (e.g., UUID or site-prefixed capture ID). |
| `file_name` | `string` | Yes | Relative filename of the scrubbed, resized (<=1280px) image stored in staging or the Hugging Face dataset repository. |
| `source` | `string` | Yes | Origin of the image. 'bin_in_situ' = captured inside the 45-degree mirror bin chamber; 'community_upload' = submitted via web_app/. Never mix community_upload into the mirror mass-estimation pipeline or held-out in-situ benchmark test set. |
| `material_class` | `string` | Yes | Primary V1 local waste material class, 'Multi_Class' for clustered bin scenes with multiple waste categories, or 'Unlabeled' (permitted only while review_status is 'pending_review'). |
| `animal_visit` | `boolean` | Yes | True if an animal (e.g., bird, rodent, dog, monkey) is present or triggered the capture. |
| `mass_min_g` | `number | null` | Yes | Lower bound of the estimated item mass in grams. Mass must always be reported as a range (mass_min_g, mass_max_g), never a single exact number. |
| `mass_max_g` | `number | null` | Yes | Upper bound of the estimated item mass in grams (must be >= mass_min_g when both are non-null). |
| `mass_estimation_method` | `string` | No | Method used to derive the mass range. Prefer 'lookup_table' for known local packaging; fall back to 'mirror_volume' for bin_in_situ records only. |
| `location` | `string | null` | Yes | Coarse location or deployment site label (e.g., 'Gaborone - Main Mall'). Never store precise GPS coordinates. |
| `timestamp` | `string` | Yes | Capture or submission timestamp in ISO 8601 UTC format (e.g., '2026-12-16T11:30:00Z'). |
| `cc_by_4_consent` | `boolean` | Yes | Explicit confirmation that the image may be published under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. |
| `review_status` | `string` | No | Moderation state. Public uploads enter 'pending_review' before promotion via 'auto_approved', 'community_verified', or manual 'approved'. |
| `exif_stripped` | `boolean` | No | Confirms EXIF/GPS metadata has been stripped prior to storage. |
| `max_dimension_px` | `integer` | No | Longest edge of the saved image in pixels (capped at 1280px). |
| `parent_image_id` | `string | null` | No | Optional image_id of the raw multi-item scene this cropped item was extracted from. |
| `item_name` | `string | null` | No | Optional specific item name suggested by AI or reviewer (e.g., 'chips_packet', 'plastic_water_bottle'). |
| `bbox` | `array | null` | No | Optional bounding box [x1, y1, x2, y2] in pixel coordinates within the parent scene image. |
| `ai_confidence` | `number | null` | No | Optional AI detector confidence score between 0.0 and 1.0. |
| `image_dhash` | `string | null` | No | Optional 64-bit perceptual difference hash (hex) used for duplicate detection. |
| `verification_votes` | `integer | null` | No | Optional count of confirming community verification votes. |
| `spam_flags` | `integer | null` | No | Optional count of community spam/invalid flags. |
| `scene_type` | `string | null` | No | Optional scene classification: 'clustered_bin' for multi-item community photos or 'single_item' for isolated bin_in_situ/cropped items. |
| `present_classes` | `array | null` | No | Optional multi-label checklist of all V1 waste categories visible in the photo. |
| `class_confidences` | `object | null` | No | Optional mapping of detected V1 waste class name to highest AI confidence score (0.0 to 1.0). |
| `notes` | `string | null` | No | Optional free-text notes from the annotator or reviewer (e.g., local brand/packaging type, occlusion, contamination). |

## 5. Range-Based Mass Estimation Policy

Mass estimates are **always reported as a range** (`mass_min_g`, `mass_max_g`) — never a single exact mass value:

1. **Lookup table first (`lookup_table`):** Known Botswana packaging types resolve to empirically weighed empty mass ranges (`data/botswana_packaging_weights.json`).
2. **45° mirror geometric fallback (`mirror_volume`, `bin_in_situ` only):** Unknown items captured inside the mirror bin chamber combine front + 45°-mirror side bounding boxes, calibration scale (`px_per_cm`), and material bulk density ranges to output `(mass_min_g, mass_max_g)`.

### Weighed Botswana Packaging Lookup Table (V1)

| Item Key | V1 Class | Empty Mass Range | Notes |
| --- | --- | :---: | --- |
| `pet_bottle_330ml` | `PET` | 12.0–18.0 g | Empty 330ml PET soft-drink/water bottle with cap. |
| `pet_bottle_500ml` | `PET` | 15.0–24.0 g | Empty 500ml PET beverage bottle (e.g., Bonaqua, Coca-Cola). |
| `pet_bottle_1l` | `PET` | 26.0–36.0 g | Empty 1L PET beverage bottle with cap. |
| `pet_bottle_2l` | `PET` | 42.0–54.0 g | Empty 2L PET soft-drink bottle with cap. |
| `aluminum_can_330ml` | `Metal` | 12.5–15.5 g | Empty standard 330ml aluminium beverage can. |
| `aluminum_can_440ml` | `Metal` | 15.0–18.5 g | Empty 440ml/500ml tall aluminium beverage can. |
| `hdpe_milk_bottle_2l` | `HDPE` | 45.0–65.0 g | Empty 2L opaque HDPE milk jug (e.g., Clover, Parmalat). |
| `chips_packet_small` | `Other` | 4.0–9.0 g | Empty small multi-layer foil snack/chips packet (30g-45g retail size). |
| `cardboard_carton_1l` | `Paper_Cardboard` | 25.0–38.0 g | Empty 1L UHT milk or juice carton (Tetra Pak / gable-top). |
| `glass_bottle_330ml` | `Glass` | 185.0–240.0 g | Empty 330ml glass beverage bottle (e.g., St Louis, Savanna, soda). |

## 6. Privacy, EXIF Scrubbing & Moderation Protocol

- **EXIF/GPS scrubbing:** Every uploaded and captured image has orientation normalized and all EXIF/GPS/XMP/IPTC metadata stripped by rebuilding clean RGB pixel buffers before saving as JPEG.
- **Resolution cap:** All saved images are resized so the longest edge is `<= 1280px`.
- **Coarse location only:** Only coarse city/area strings (e.g., `"Gaborone"`) are stored; precise GPS coordinates are never collected.
- **Quarantine before publication:** All public uploads stage in a local/private `pending_review/` queue and require explicit **CC BY 4.0 consent** and human admin approval before entering the public dataset.

## 7. License & Citation

This dataset is released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.

```bibtex
@dataset{botswana_waste_dataset_2026,
  title     = {Botswana Waste Dataset},
  author    = {Ngorima, Nyasha and Contributors},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/Nyasha7ngorima/Botswana-Waste-Dataset},
  license   = {CC-BY-4.0}
}
```
