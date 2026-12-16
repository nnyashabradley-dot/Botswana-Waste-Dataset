# Botswana Waste Dataset — Labeling Guide (V1)

This guide defines how annotators and reviewers label images for the Botswana Waste Dataset. All records must conform to [`data/metadata_schema.json`](../data/metadata_schema.json).

## 1. V1 Material Classes

Assign the single primary `material_class` that best represents the foreground waste item:

| Class | Examples (Local Context) | Notes |
| --- | --- | --- |
| `PET` | Clear/tinted soft-drink and water bottles (e.g., 500 ml / 2 L beverage bottles), clear clamshell trays | Look for resin code `#1` or typical neck/cap profile. |
| `HDPE` | Milk jugs, opaque detergent/bleach bottles, thick shopping bags, bottle caps | Typically opaque/semi-opaque rigid plastic (resin code `#2`). |
| `Metal` | Aluminium beverage cans, tin/steel food cans, foil trays, metal bottle caps | Include crushed cans. |
| `Paper_Cardboard` | Corrugated boxes, food cartons, newspapers, office paper, paper cups/bags | Include lightly soiled food packaging unless predominantly food waste. |
| `Glass` | Beverage bottles, jars, intact or broken glass containers | Note occlusion or shatter risk in `notes` if relevant. |
| `Organic` | Food scraps, fruit peels, leaves, yard waste, biodegradable leftovers | Use when organic matter is the primary item, not just trace residue inside a bottle. |
| `Other` | Multi-layer foil pouches (chip packets), styrofoam, textiles, rubber, e-waste, unidentifiable items | Do not invent clinical/hazardous classes in V1; use `Other` and add context in `notes`. |

## 2. `animal_visit` Flag

Set `animal_visit` to `true` whenever a bird, rodent, dog, monkey, or other animal appears in the frame or triggered the bin lid motion capture. Keep `animal_visit: false` for all normal waste captures.

## 3. Strict Source Separation

Every record MUST set `source` accurately:

- `bin_in_situ`: Captured automatically inside the calibrated 45° mirror bin chamber by `capture_app/`.
- `community_upload`: Submitted by members of the public via `web_app/`.

**Hard rules:**
- Never mix `community_upload` images into the 45° mirror mass-estimation pipeline.
- Never include `community_upload` images in the held-out in-situ benchmark test set.

## 4. Mass Estimation Policy

- Always record mass as a **range** (`mass_min_g`, `mass_max_g`) in grams — never report a single exact mass estimate.
- Use the weighed local packaging **lookup table** (`mass_estimation_method: "lookup_table"`) first whenever the packaging type is recognized.
- Fall back to 45° mirror-based volume estimation (`mass_estimation_method: "mirror_volume"`) **only** for `bin_in_situ` images.
- If mass cannot be estimated reliably, set both `mass_min_g` and `mass_max_g` to `null` and `mass_estimation_method` to `"none"`.

## 5. Privacy, Quarantine & Licensing Checks (Admin Review)

Before promoting any `community_upload` image out of `pending_review/`:

1. Confirm explicit **CC BY 4.0 consent** (`cc_by_4_consent: true`).
2. Confirm **EXIF/GPS metadata is stripped** (`exif_stripped: true`) and longest edge is `<= 1280px`.
3. Reject images containing identifiable faces, license plates, private documents, or non-waste spam.
4. Keep `location` coarse (e.g., `"Gaborone - Main Mall"`), never precise GPS coordinates.
