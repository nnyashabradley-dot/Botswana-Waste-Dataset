"""Local vs. imported waste classifier benchmark on strictly held-out ``bin_in_situ`` data.

Enforces GEMINI.md hard constraint #2:
``community_upload`` images are NEVER included in the held-out in-situ benchmark
test split.

Supports ``--synthetic-smoke-test`` to generate tiny synthetic V1-class images,
run both an off-the-shelf imported baseline and a locally trained lightweight
classifier end-to-end, and write a clean Markdown summary to
``docs/benchmark_report.md``.
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "benchmark_report.md"

V1_CLASSES = [
    "PET",
    "HDPE",
    "Metal",
    "Paper_Cardboard",
    "Glass",
    "Organic",
    "Other",
]


@dataclass(frozen=True)
class EvalMetrics:
    """Classification metrics for one model evaluated on the held-out in-situ test split."""

    model_name: str
    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    total_samples: int


# ---------------------------------------------------------------------------
# Strict source-separated splitting
# ---------------------------------------------------------------------------
def split_in_situ_benchmark(
    metadata_df: pd.DataFrame,
    test_ratio: float = 0.30,
    seed: int = 42,
    allow_community_in_train: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Create stratified train/test splits with ZERO ``community_upload`` rows in test.

    Returns:
        (train_df, test_df, excluded_community_count)
    """
    required_cols = {"image_id", "file_name", "source", "material_class"}
    missing = required_cols - set(metadata_df.columns)
    if missing:
        raise ValueError(f"Metadata DataFrame missing required columns: {sorted(missing)}")

    valid_df = metadata_df[metadata_df["material_class"].isin(V1_CLASSES)].copy()
    in_situ_df = valid_df[valid_df["source"] == "bin_in_situ"].copy()
    community_df = valid_df[valid_df["source"] == "community_upload"].copy()
    excluded_community = len(community_df)

    if in_situ_df.empty:
        raise ValueError(
            "No labeled 'bin_in_situ' records available for the held-out in-situ benchmark test split."
        )

    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for cls in V1_CLASSES:
        cls_df = in_situ_df[in_situ_df["material_class"] == cls]
        if cls_df.empty:
            continue
        indices = cls_df.index.to_numpy().copy()
        rng.shuffle(indices)
        n_test = max(1, int(round(len(indices) * test_ratio))) if len(indices) > 1 else 0
        if n_test >= len(indices):
            n_test = len(indices) - 1
        test_idx = indices[:n_test]
        train_idx = indices[n_test:]
        if len(train_idx):
            train_parts.append(in_situ_df.loc[train_idx])
        if len(test_idx):
            test_parts.append(in_situ_df.loc[test_idx])

    if not test_parts or not train_parts:
        raise ValueError(
            "Not enough 'bin_in_situ' samples per class to form non-empty train and test splits."
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    if allow_community_in_train and not community_df.empty:
        train_df = pd.concat([train_df, community_df], ignore_index=True)

    # Hard invariant: test split must contain strictly bin_in_situ rows only
    assert (test_df["source"] == "bin_in_situ").all(), "Leakage detected: non-bin_in_situ in test split!"
    assert set(train_df["image_id"]).isdisjoint(set(test_df["image_id"])), "Train/test ID overlap!"

    return train_df, test_df, excluded_community


# ---------------------------------------------------------------------------
# Feature extraction & lightweight models
# ---------------------------------------------------------------------------
def extract_image_features(image_path: Path, size: int = 64) -> np.ndarray:
    """Extract a compact normalized RGB + HSV + edge-magnitude feature vector."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    # RGB mean/std + 8-bin per-channel histograms
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

    feats: list[np.ndarray] = [
        rgb.mean(axis=(0, 1)),
        rgb.std(axis=(0, 1)),
    ]
    for ch in range(3):
        hist = cv2.calcHist([resized], [ch], None, [8], [0, 256]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)
    for ch, upper in ((0, 180), (1, 256), (2, 256)):
        hist = cv2.calcHist([hsv], [ch], None, [8], [0, upper]).flatten()
        hist = hist / (hist.sum() + 1e-6)
        feats.append(hist)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.array([float(np.mean(edges > 0))], dtype=np.float32)
    feats.append(edge_density)

    return np.concatenate(feats).astype(np.float32)


class ImportedTrashNetBaseline:
    """Off-the-shelf imported baseline proxy (TrashNet 6-class heuristic prior).

    Simulates an imported Western dataset classifier that lacks local Botswana
    packaging priors (e.g., conflating local PET/HDPE/chips packets or struggling
    with Organic/Other classes absent from standard TrashNet).
    """

    name = "Imported_TrashNet_Baseline"

    def predict(self, image_paths: list[Path]) -> list[str]:
        preds: list[str] = []
        for path in image_paths:
            img = cv2.imread(str(path))
            if img is None:
                preds.append("Other")
                continue
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mean_h, mean_s, mean_v = hsv.mean(axis=(0, 1))
            # Simplistic Western TrashNet-like appearance heuristic
            if mean_s < 40 and mean_v > 140:
                preds.append("Metal")
            elif 10 <= mean_h <= 28 and mean_s >= 50:
                preds.append("Paper_Cardboard")
            elif 35 <= mean_h <= 85 and mean_s >= 60:
                preds.append("Glass")
            elif 90 <= mean_h <= 135:
                preds.append("PET")
            else:
                preds.append("Other")
        return preds


class LocalRidgeImageClassifier:
    """Lightweight locally trained multi-class regularized linear classifier.

    Trained exclusively on local Botswana waste features (serving as the
    lightweight edge-model counterpart prior to full MobileNetV3/TFLite export).
    """

    name = "Local_Botswana_Lightweight_Classifier"

    def __init__(self, reg_lambda: float = 1e-2) -> None:
        self.reg_lambda = reg_lambda
        self.classes_: list[str] = []
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: list[str]) -> "LocalRidgeImageClassifier":
        self.classes_ = sorted(set(y))
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True) + 1e-6
        Xn = (X - self.mean_) / self.std_
        Xb = np.hstack([Xn, np.ones((Xn.shape[0], 1), dtype=np.float32)])

        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        Y = np.zeros((len(y), len(self.classes_)), dtype=np.float32)
        for row_i, label in enumerate(y):
            Y[row_i, class_to_idx[label]] = 1.0

        d = Xb.shape[1]
        reg = self.reg_lambda * np.eye(d, dtype=np.float32)
        reg[-1, -1] = 0.0  # Do not regularize bias term
        self.weights_ = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
        return self

    def predict(self, X: np.ndarray) -> list[str]:
        if self.weights_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Classifier must be fit before calling predict().")
        Xn = (X - self.mean_) / self.std_
        Xb = np.hstack([Xn, np.ones((Xn.shape[0], 1), dtype=np.float32)])
        scores = Xb @ self.weights_
        pred_indices = np.argmax(scores, axis=1)
        return [self.classes_[int(i)] for i in pred_indices]


def compute_metrics(model_name: str, y_true: list[str], y_pred: list[str]) -> EvalMetrics:
    """Compute accuracy, macro-F1, and per-class F1 across observed classes."""
    assert len(y_true) == len(y_pred) and len(y_true) > 0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    accuracy = correct / len(y_true)

    present_classes = [c for c in V1_CLASSES if c in set(y_true)]
    per_class_f1: dict[str, float] = {}
    for cls in present_classes:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b == cls)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != cls and b == cls)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == cls and b != cls)
        denom = (2 * tp) + fp + fn
        per_class_f1[cls] = (2 * tp / denom) if denom > 0 else 0.0

    macro_f1 = float(np.mean(list(per_class_f1.values()))) if per_class_f1 else 0.0
    return EvalMetrics(
        model_name=model_name,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        total_samples=len(y_true),
    )


# ---------------------------------------------------------------------------
# Synthetic dataset generator for --synthetic-smoke-test
# ---------------------------------------------------------------------------
# Distinct synthetic visual prototypes (BGR base color + geometric texture)
SYNTHETIC_CLASS_STYLES: dict[str, tuple[tuple[int, int, int], str]] = {
    "PET": ((210, 165, 65), "stripes"),
    "HDPE": ((230, 235, 240), "circle"),
    "Metal": ((170, 175, 180), "grid"),
    "Paper_Cardboard": ((70, 130, 175), "box"),
    "Glass": ((65, 155, 75), "bottle"),
    "Organic": ((45, 95, 125), "dots"),
    "Other": ((165, 60, 185), "diagonal"),
}


def generate_synthetic_benchmark_dataset(
    root_dir: Path,
    per_class_in_situ: int = 10,
    per_class_community: int = 2,
    seed: int = 42,
) -> tuple[Path, pd.DataFrame]:
    """Generate tiny synthetic RGB images across all V1 classes + both sources."""
    rng = np.random.default_rng(seed)
    images_dir = root_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    def _draw_sample(cls: str, idx: int, source: str) -> None:
        base_bgr, pattern = SYNTHETIC_CLASS_STYLES[cls]
        noise = rng.integers(-18, 19, size=(64, 64, 3), dtype=np.int16)
        canvas = np.clip(np.array(base_bgr, dtype=np.int16) + noise, 0, 255).astype(np.uint8)

        if pattern == "stripes":
            for y in range(8, 56, 8):
                cv2.line(canvas, (10, y), (54, y), (255, 255, 255), 2)
        elif pattern == "circle":
            cv2.circle(canvas, (32, 32), 18, (180, 90, 40), -1)
        elif pattern == "grid":
            for k in range(12, 56, 10):
                cv2.line(canvas, (k, 8), (k, 56), (90, 90, 90), 1)
                cv2.line(canvas, (8, k), (56, k), (90, 90, 90), 1)
        elif pattern == "box":
            cv2.rectangle(canvas, (12, 14), (52, 50), (40, 80, 120), 3)
        elif pattern == "bottle":
            cv2.rectangle(canvas, (22, 16), (42, 54), (30, 110, 40), -1)
            cv2.rectangle(canvas, (27, 6), (37, 16), (20, 80, 30), -1)
        elif pattern == "dots":
            for _ in range(12):
                cx = int(rng.integers(10, 54))
                cy = int(rng.integers(10, 54))
                cv2.circle(canvas, (cx, cy), 4, (20, 170, 90), -1)
        else:
            cv2.line(canvas, (6, 6), (58, 58), (240, 220, 40), 4)
            cv2.line(canvas, (58, 6), (6, 58), (240, 220, 40), 4)

        image_id = f"{source[:3]}_{cls.lower()}_{idx:03d}"
        file_name = f"{image_id}.jpg"
        cv2.imwrite(str(images_dir / file_name), canvas)
        rows.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "source": source,
                "material_class": cls,
            }
        )

    for cls in V1_CLASSES:
        for i in range(per_class_in_situ):
            _draw_sample(cls, i, "bin_in_situ")
        for j in range(per_class_community):
            _draw_sample(cls, j, "community_upload")

    df = pd.DataFrame(rows)
    df.to_csv(root_dir / "metadata.csv", index=False)
    return images_dir, df


def render_benchmark_report(
    baseline: EvalMetrics,
    local: EvalMetrics,
    train_count: int,
    test_count: int,
    excluded_community: int,
    synthetic_mode: bool,
) -> str:
    """Render a clean Markdown benchmark comparison report."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mode_label = (
        "Synthetic Smoke Test (`--synthetic-smoke-test`)"
        if synthetic_mode
        else "Real Botswana `bin_in_situ` Dataset"
    )

    lines = [
        "# Botswana Waste Dataset — Local vs. Imported Benchmark Report",
        "",
        f"- **Generated:** {now_iso}",
        f"- **Run Mode:** {mode_label}",
        f"- **In-Situ Train Split (`bin_in_situ`):** {train_count} images",
        f"- **Held-Out In-Situ Test Split (`bin_in_situ` ONLY):** {test_count} images",
        f"- **`community_upload` Rows Excluded from Test Split:** {excluded_community} (strictly enforced per `GEMINI.md`)",
        "",
    ]
    if synthetic_mode:
        lines.extend(
            [
                "> **Note:** This report was produced by `--synthetic-smoke-test` using generated 64×64 RGB test images to verify end-to-end training, evaluation, and strict `bin_in_situ` split isolation. Re-run against real labeled `bin_in_situ` images once deployment collection reaches target volume.",
                "",
            ]
        )

    acc_delta = (local.accuracy - baseline.accuracy) * 100.0
    f1_delta = (local.macro_f1 - baseline.macro_f1) * 100.0

    lines.extend(
        [
            "## Overall Comparison (Held-Out `bin_in_situ` Test Split)",
            "",
            "| Model | Accuracy | Macro-F1 | Test Samples |",
            "| --- | ---: | ---: | ---: |",
            f"| `{baseline.model_name}` | {baseline.accuracy * 100:.1f}% | {baseline.macro_f1 * 100:.1f}% | {baseline.total_samples} |",
            f"| `{local.model_name}` | {local.accuracy * 100:.1f}% | {local.macro_f1 * 100:.1f}% | {local.total_samples} |",
            f"| **Delta (Local − Imported)** | **{acc_delta:+.1f} pp** | **{f1_delta:+.1f} pp** | — |",
            "",
            "## Per-Class F1 Breakdown",
            "",
            "| V1 Class | Imported Baseline F1 | Local Lightweight F1 |",
            "| --- | ---: | ---: |",
        ]
    )

    for cls in V1_CLASSES:
        if cls in baseline.per_class_f1 or cls in local.per_class_f1:
            b_f1 = baseline.per_class_f1.get(cls, 0.0) * 100.0
            l_f1 = local.per_class_f1.get(cls, 0.0) * 100.0
            lines.append(f"| `{cls}` | {b_f1:.1f}% | {l_f1:.1f}% |")

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    images_dir: Path,
    metadata_df: pd.DataFrame,
    report_path: Path = DEFAULT_REPORT_PATH,
    test_ratio: float = 0.30,
    seed: int = 42,
    synthetic_mode: bool = False,
) -> dict[str, Any]:
    """Train local lightweight model, compare against imported baseline, and write report."""
    train_df, test_df, excluded_community = split_in_situ_benchmark(
        metadata_df,
        test_ratio=test_ratio,
        seed=seed,
    )

    train_paths = [images_dir / Path(fn).name for fn in train_df["file_name"]]
    test_paths = [images_dir / Path(fn).name for fn in test_df["file_name"]]

    X_train = np.vstack([extract_image_features(p) for p in train_paths])
    y_train = train_df["material_class"].tolist()
    X_test = np.vstack([extract_image_features(p) for p in test_paths])
    y_test = test_df["material_class"].tolist()

    baseline_model = ImportedTrashNetBaseline()
    baseline_preds = baseline_model.predict(test_paths)
    baseline_metrics = compute_metrics(baseline_model.name, y_test, baseline_preds)

    local_model = LocalRidgeImageClassifier()
    local_model.fit(X_train, y_train)
    local_preds = local_model.predict(X_test)
    local_metrics = compute_metrics(local_model.name, y_test, local_preds)

    report_md = render_benchmark_report(
        baseline=baseline_metrics,
        local=local_metrics,
        train_count=len(train_df),
        test_count=len(test_df),
        excluded_community=excluded_community,
        synthetic_mode=synthetic_mode,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    return {
        "baseline": baseline_metrics,
        "local": local_metrics,
        "train_count": len(train_df),
        "test_count": len(test_df),
        "excluded_community": excluded_community,
        "test_sources": set(test_df["source"].tolist()),
        "report_path": report_path,
    }


def run_synthetic_smoke_test(
    report_path: Path = DEFAULT_REPORT_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate synthetic images in a temp dir, run benchmark, and write report."""
    with tempfile.TemporaryDirectory() as tmp:
        images_dir, df = generate_synthetic_benchmark_dataset(Path(tmp), seed=seed)
        return run_benchmark(
            images_dir=images_dir,
            metadata_df=df,
            report_path=report_path,
            seed=seed,
            synthetic_mode=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark imported baseline vs. local lightweight classifier on bin_in_situ data."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=REPO_ROOT / "approved" / "images",
        help="Directory containing labeled dataset images (default: ./approved/images).",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=REPO_ROOT / "approved" / "metadata.csv",
        help="Metadata CSV containing image_id, file_name, source, material_class.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Output Markdown benchmark report path (default: ./docs/benchmark_report.md).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.30,
        help="Fraction of bin_in_situ samples held out for testing (default: 0.30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified train/test splitting (default: 42).",
    )
    parser.add_argument(
        "--synthetic-smoke-test",
        action="store_true",
        help="Generate tiny synthetic V1 images, run train/eval end-to-end, and write report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.synthetic_smoke_test:
        res = run_synthetic_smoke_test(report_path=args.report_path, seed=args.seed)
    else:
        if not args.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata CSV not found: {args.metadata_csv}")
        df = pd.read_csv(args.metadata_csv, dtype=str, keep_default_na=False)
        res = run_benchmark(
            images_dir=args.images_dir,
            metadata_df=df,
            report_path=args.report_path,
            test_ratio=args.test_ratio,
            seed=args.seed,
            synthetic_mode=False,
        )

    print(
        f"Benchmark complete -> {res['report_path']} | "
        f"baseline acc={res['baseline'].accuracy * 100:.1f}% | "
        f"local acc={res['local'].accuracy * 100:.1f}% | "
        f"excluded community_upload={res['excluded_community']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
