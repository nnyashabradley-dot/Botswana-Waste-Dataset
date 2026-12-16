# Botswana Waste Dataset — Local vs. Imported Benchmark Report

- **Generated:** 2026-12-16 13:02 UTC
- **Run Mode:** Synthetic Smoke Test (`--synthetic-smoke-test`)
- **In-Situ Train Split (`bin_in_situ`):** 49 images
- **Held-Out In-Situ Test Split (`bin_in_situ` ONLY):** 21 images
- **`community_upload` Rows Excluded from Test Split:** 14 (strictly enforced per `GEMINI.md`)

> **Note:** This report was produced by `--synthetic-smoke-test` using generated 64×64 RGB test images to verify end-to-end training, evaluation, and strict `bin_in_situ` split isolation. Re-run against real labeled `bin_in_situ` images once deployment collection reaches target volume.

## Overall Comparison (Held-Out `bin_in_situ` Test Split)

| Model | Accuracy | Macro-F1 | Test Samples |
| --- | ---: | ---: | ---: |
| `Imported_TrashNet_Baseline` | 71.4% | 61.9% | 21 |
| `Local_Botswana_Lightweight_Classifier` | 100.0% | 100.0% | 21 |
| **Delta (Local − Imported)** | **+28.6 pp** | **+38.1 pp** | — |

## Per-Class F1 Breakdown

| V1 Class | Imported Baseline F1 | Local Lightweight F1 |
| --- | ---: | ---: |
| `PET` | 100.0% | 100.0% |
| `HDPE` | 0.0% | 100.0% |
| `Metal` | 100.0% | 100.0% |
| `Paper_Cardboard` | 66.7% | 100.0% |
| `Glass` | 100.0% | 100.0% |
| `Organic` | 0.0% | 100.0% |
| `Other` | 66.7% | 100.0% |
