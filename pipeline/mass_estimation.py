"""Mass range estimation for Botswana Waste Dataset items.

Always outputs mass as a range ``(mass_min_g, mass_max_g)`` — never a single
exact number. Checks the weighed Botswana packaging lookup table first, and
falls back to geometric volume estimation from the front + 45-degree mirror
side bounding boxes for ``bin_in_situ`` records only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = REPO_ROOT / "data" / "botswana_packaging_weights.json"

# Effective empty-item bulk density ranges (g / cm^3 of bounding-box volume)
# accounting for hollow geometry and crush/fill variation inside the bin chute.
MATERIAL_BULK_DENSITY_G_PER_CM3: dict[str, tuple[float, float]] = {
    "PET": (0.025, 0.055),
    "HDPE": (0.030, 0.070),
    "Metal": (0.032, 0.065),
    "Paper_Cardboard": (0.035, 0.090),
    "Glass": (0.350, 0.650),
    "Organic": (0.300, 0.650),
    "Other": (0.020, 0.120),
}

# Bounding-box shape fill-factor range (ellipsoid/cylinder ~0.52-0.79)
SHAPE_FILL_FACTOR_RANGE: tuple[float, float] = (0.55, 0.80)


@dataclass(frozen=True)
class MassEstimate:
    """Structured range-based mass estimate."""

    mass_min_g: float | None
    mass_max_g: float | None
    method: str  # "lookup_table" | "mirror_volume" | "none"
    matched_item: str | None = None
    estimated_volume_cm3: float | None = None


def normalize_item_key(name: str) -> str:
    """Normalize an item name into snake_case lookup key format."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def load_packaging_weights(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> dict[str, dict[str, Any]]:
    """Load the Botswana empty packaging weight lookup table."""
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    items = payload.get("items", {})
    return {normalize_item_key(k): v for k, v in items.items()}


def _validate_bbox(bbox: list[float] | tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise ValueError(f"Bounding box must have 4 coordinates [x1, y1, x2, y2], got {len(bbox)}.")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Bounding box must have positive width and height: {bbox}")
    return x1, y1, x2, y2


def estimate_mass_details(
    item_name: str | None = None,
    material_class: str = "Other",
    front_bbox: list[float] | tuple[float, float, float, float] | None = None,
    mirror_side_bbox: list[float] | tuple[float, float, float, float] | None = None,
    px_per_cm: float | None = None,
    source: str = "bin_in_situ",
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
) -> MassEstimate:
    """Estimate a mass range using lookup table first, then 45-degree mirror fallback.

    Enforces strict source separation: ``community_upload`` records are never
    processed through the 45-degree mirror volume estimation pipeline.
    """
    if source not in ("bin_in_situ", "community_upload"):
        raise ValueError(f"Invalid source {source!r}; expected 'bin_in_situ' or 'community_upload'.")

    # 1. Weighed Botswana packaging lookup table first
    if item_name:
        key = normalize_item_key(item_name)
        table = load_packaging_weights(weights_path)
        if key in table:
            entry = table[key]
            m_min = round(float(entry["mass_min_g"]), 2)
            m_max = round(float(entry["mass_max_g"]), 2)
            if m_max <= m_min:
                m_max = round(m_min + 1.0, 2)
            return MassEstimate(
                mass_min_g=m_min,
                mass_max_g=m_max,
                method="lookup_table",
                matched_item=key,
                estimated_volume_cm3=None,
            )

    # 2. 45-degree mirror geometric fallback (strictly bin_in_situ only)
    if source != "bin_in_situ":
        raise ValueError(
            "45-degree mirror volume estimation is strictly forbidden for 'community_upload' images. "
            "Use a weighed lookup-table item_name or leave mass range null."
        )

    if front_bbox is None or mirror_side_bbox is None or px_per_cm is None:
        return MassEstimate(mass_min_g=None, mass_max_g=None, method="none")

    if px_per_cm <= 0:
        raise ValueError(f"px_per_cm calibration scale must be positive, got {px_per_cm}.")

    fx1, fy1, fx2, fy2 = _validate_bbox(front_bbox)
    mx1, my1, mx2, my2 = _validate_bbox(mirror_side_bbox)

    width_cm = (fx2 - fx1) / px_per_cm
    height_front_cm = (fy2 - fy1) / px_per_cm
    depth_cm = (mx2 - mx1) / px_per_cm
    height_side_cm = (my2 - my1) / px_per_cm
    height_cm = 0.5 * (height_front_cm + height_side_cm)

    box_volume_cm3 = width_cm * depth_cm * height_cm
    rho_min, rho_max = MATERIAL_BULK_DENSITY_G_PER_CM3.get(
        material_class,
        MATERIAL_BULK_DENSITY_G_PER_CM3["Other"],
    )
    fill_min, fill_max = SHAPE_FILL_FACTOR_RANGE

    mass_min_g = round(max(0.5, box_volume_cm3 * fill_min * rho_min), 1)
    mass_max_g = round(max(mass_min_g + 0.5, box_volume_cm3 * fill_max * rho_max), 1)

    return MassEstimate(
        mass_min_g=mass_min_g,
        mass_max_g=mass_max_g,
        method="mirror_volume",
        matched_item=None,
        estimated_volume_cm3=round(box_volume_cm3, 1),
    )


def estimate_mass_range(
    item_name: str | None = None,
    material_class: str = "Other",
    front_bbox: list[float] | tuple[float, float, float, float] | None = None,
    mirror_side_bbox: list[float] | tuple[float, float, float, float] | None = None,
    px_per_cm: float | None = None,
    source: str = "bin_in_situ",
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
) -> tuple[float | None, float | None]:
    """Return ``(mass_min_g, mass_max_g)`` range in grams (never a single point estimate)."""
    result = estimate_mass_details(
        item_name=item_name,
        material_class=material_class,
        front_bbox=front_bbox,
        mirror_side_bbox=mirror_side_bbox,
        px_per_cm=px_per_cm,
        source=source,
        weights_path=weights_path,
    )
    return result.mass_min_g, result.mass_max_g
