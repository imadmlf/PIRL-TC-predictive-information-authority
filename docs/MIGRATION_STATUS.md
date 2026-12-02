# GitHub v1.0.0 — migration and verification

Source: Google Drive `PHDWORK/fullpaper1withPID`, REV4, 28 November 2026. Only Paper 1 with PID is included. The original source is unchanged.

## Preserved assets

- Eight live modules; 14 chapter/synthesis notebooks plus the historical comparison notebook; 38 original checkpoints; all original result and training-log records; original report and methodology; 13 editable DOT and 13 SVG controller architectures; historical figures ZIP containing 54 original plots; legacy research scripts.
- Original notebook names remain unchanged. Source paths and notebook imports were adapted to `src/`, and result/comparison paths to their new directories. The source documentation under `docs/` retains historical terminology and may refer to pre-migration paths; use the root README for current commands.
- `mono_D.npz` and the two largest episode CSVs are stored as exact binary chunks and restored locally with SHA-256 checks. The figure archive is retained as a ZIP, with three selected plots directly available. The original root ZIP and duplicate folder README copies are not redundantly committed.

## Local validation, 2 December 2026

The locally reconstructed layout used the same path adaptations and the original assets. All 40 original data/checkpoint manifest entries matched. All eight Python modules compiled; all 15 notebooks passed format validation and their Python code cells compiled. The common chapter engine executed the 28 methods on CALIBRATION and EVALUATION (56 method/partition rows), compared 12 metrics to the frozen table and passed every comparison. Maximum absolute delta: 3.552713678800501e-15. Both historical comparison functions executed successfully (18 and 13 rows). See the CSV in `results/reproducibility/`.

This was not a fresh GitHub clone or an individual execution of all 15 notebooks. No new training, independent TEST evaluation or physical-building validation was performed. The original scientific limitations and protocol confounding remain.
