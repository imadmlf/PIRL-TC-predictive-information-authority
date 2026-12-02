# PIRL-TC — Predictive Information Authority

**Paper 1 with PID · Aalborg Room D · Research code**

This repository studies when future information deserves to change the action of a thermal controller. It combines a classical PID reference with bounded residual reinforcement learning, semantic forecasting, uncertainty-aware predictive authority, value of information (VoI), and physically actionable predictive decisions. Its scope is exclusively Paper 1 with PID; Paper 2 and independent experimental campaigns are excluded.

**Author:** Imad Maalouf · [Email](mailto:imadmaalouf02@gmail.com) · [GitHub @imadmlf](https://github.com/imadmlf)

> **Version 1.0.0 — Paper 1 with PID (source revision REV4).** The scientific reference is REV4 (28 November 2026), with numerical results inherited from REV3. A local reconstruction of this GitHub layout reproduced all 28 methods on CALIBRATION and EVALUATION using the original checkpoints. See [validation and migration notes](docs/MIGRATION_STATUS.md).

## Global scientific architecture

### Animated architecture


<p align="center">
  <img src="architectures/global_scientific_architecture.gif" alt="Animated PIRL-TC global scientific architecture" width="1000">
</p>




Conceptual synthesis of the research trajectory: measured disturbances and indoor temperature, classical PID, bounded residual RL, causal forecasting, uncertainty, value of information (VoI), predictive authority and actionability, constrained valve control, and thermal feedback. Not all experimental variants use all blocks. The comfort band (20–24 °C) is a control objective, not a guarantee of continuous comfort or physical deployment.

### Original scientific diagram

```mermaid
flowchart TD
    A[Measured disturbances and indoor temperature] --> B[Calibrated thermal simulator]
    A --> C[Classical PID]
    A --> D[Causal forecast and future representation]
    D --> E[Uncertainty and value of information]
    C --> F[Bounded residual RL proposal]
    D --> F
    E --> G[Predictive authority and actionability]
    F --> G
    C --> H[Constrained valve command]
    G --> H
    H --> B
    B --> I[Comfort, tracking, valve proxy and mobility]
    B --> C
```

## Repository architecture

```text
src/             Python implementation
notebooks/       Scientific experiments and synthesis
data/            Prepared Room D data and provenance
checkpoints/     Frozen trained models and checksums
results/         Historical metrics and training logs
figures/         Scientific figures
architectures/   Controller diagrams
docs/            Methodology, research narrative and history
comparison/      Historical PI–PID comparison only
audit/           Preparation-window audit
archive/         Legacy research scripts
runs/            Local new runs (not tracked)
```

## Role of each directory

| Directory | Purpose |
|---|---|
| `src/` | Thermal model, PID, TD3, SAC, PPO, training, forecasting and predictive authority mechanisms. |
| `notebooks/` | Scientific questions, hypotheses, mathematical equations, implementations and results. |
| `data/` | Prepared Aalborg Room D measurements, partitions and provenance. |
| `checkpoints/` | 38 historical trained checkpoints for experimental replay. |
| `results/` | Experimental CSV tables, training logs and reproducibility checks. |
| `figures/` | Temperature, control, comfort, cost and method comparisons. |
| `architectures/` | PID, residual RL, VoI, predictive authority and actionability diagrams. |
| `docs/` | Mathematical methodology, scientific narrative and improvement history. |
| `comparison/` | Historical PI–PID comparison already included in Paper 1 only. |
| `audit/` | Experimental transparency and preparation-window control. |
| `archive/` | Legacy scripts kept separate from executable code. |
| `runs/` | New local training/replay outputs, isolated from frozen reference files. |

### File tree (v1.0.0)

```text
PIRL-TC-predictive-information-authority/
├── README.md
├── CHANGELOG.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── src/
│   ├── physics_reference.py
│   ├── train.py
│   ├── td3.py
│   ├── run_pid.py
│   ├── extra_rl.py
│   ├── enhancement.py
│   ├── notebook_engine.py
│   └── make_live_notebooks.py
├── notebooks/
│   ├── 00_PID_Protocol_and_PID_reference.ipynb
│   ├── 00b_PID_Research_synthesis.ipynb
│   ├── 01_PID_Negative_baseline_-_direct_TD3.ipynb
│   ├── 02_PID_Residual_PID-TD3.ipynb
│   ├── 03_PID_Adaptive_predictive_authority.ipynb
│   ├── 04_PID_Information_value_-_oracle_semantic_benchmark.ipynb
│   ├── 05_PID_Learnable_semantic_forecaster.ipynb
│   ├── 06_PID_Uncertainty-aware_semantic_forecasting.ipynb
│   ├── 07_PID_Closed-loop_information_value_diagnostics.ipynb
│   ├── 08_PID_VoI-guided_residual_reinforcement_learning.ipynb
│   ├── 09_PID_Control-sufficient_future_representation.ipynb
│   ├── 10_PID_Hybrid_representation_and_actionability.ipynb
│   ├── 11_PID_Smooth_future_actionability.ipynb
│   └── 11bis_PID_Refined_hybrid_predictive_hold.ipynb
├── data/
│   ├── README.md
│   ├── SHA256.json
│   ├── episodes_D.csv
│   ├── parts/             # 15 chunks of original mono_D.npz
│   └── restore_data.py    # restores mono_D.npz locally
├── checkpoints/          # 38 historical models + manifest + README
├── results/
│   ├── tables/           # archived CSVs and two chunked episode tables
│   ├── training_logs/    # 39 original logs
│   ├── reproducibility/
│   └── restore_tables.py
├── figures/
│   ├── figures_REV2.zip   # all 54 original PNG/SVG visualizations
│   ├── performance/
│   ├── training/
│   └── comparisons/
├── architectures/        # Animated global GIF + 13 SVG diagrams + 13 DOT sources
├── docs/
│   ├── FIL_ROUGE_SCIENTIFIQUE.md
│   ├── README_LIVE_NOTEBOOKS.md
│   ├── README_ORGANISATION.md
│   ├── methodology/
│   ├── improvement_history/
│   └── REPORT.html
├── comparison/
│   ├── README.md
│   └── PI_PID/
├── audit/
│   ├── README.md
│   └── preparation_control.csv
├── archive/
│   └── research_legacy/
└── runs/
    └── README.md
```

Original notebook names are retained to preserve source traceability and generator compatibility. Binary transport limits required three large source files to be stored in chunks; restoration reproduces their original bytes. The historical figure ZIP contains all original PNG/SVG plots; selected plots are also directly browsable.

## Installation and reproducibility

Python 3.11+:

```bash
git clone https://github.com/imadmlf/PIRL-TC-predictive-information-authority.git
cd PIRL-TC-predictive-information-authority
python -m pip install -r requirements.txt notebook
python data/restore_data.py
python results/restore_tables.py
python -m compileall -q src
jupyter notebook
```

Run the notebooks in order, with a fresh kernel for each chapter. Use `LOAD_CHECKPOINT` to replay reference models or `TRAIN` for a new isolated experiment. Reference tables are used for verification only, not as simulation outputs. Do not run legacy training scripts against the frozen checkpoints. The original prepared data and checkpoints were checked against all 40 historical SHA-256 entries. The full local replay produced 56 method/partition rows; all 12 reference metrics passed (largest absolute difference: 3.552714e-15). The 15 notebooks were parsed and their Python code cells compiled; the full replay was performed through the common chapter engine, not by separately executing each notebook in a fresh GitHub checkout. No independent TEST run or retraining is claimed.

For a full replay from the repository root, run:

```bash
python -c "import sys; sys.path.insert(0, 'src'); from notebook_engine import ChapterExperiment; e=ChapterExperiment('00b'); e.run(); print(e.verify())"
```

See [replay verification CSV](results/reproducibility/GITHUB_v1.0.0_replay_verification.csv).

## Experimental framework

Room D measurements drive a calibrated heating simulation, not a physical closed-loop deployment. Sampling is 5 min, with 60 min preparation and 60 min evaluation; target 22 °C, comfort band 20–24 °C. PID gains: Kp=800, Ki=5, Kd=0.5, derivative filter 30 min. TRAIN: 951 episodes; CALIBRATION: 216; historical EVALUATION: 226; independent TEST: 328 (closed). Training seeds 11 and 23; noise seeds 1701–1703.

## Historical reference results

| Method | Minutes outside comfort | Relative cost J_PID |
|---|---:|---:|
| PID normal | 12.735699 | 3.500000 |
| PID–SAC reactive | 8.954602 | 3.335331 |
| PID–CSFR | 8.824899 | 3.350084 |
| PID–hybrid actionability | 8.889530 | 3.324282 |
| PID–smooth actionability | 9.036392 | 3.331505 |
| PID–Refined Hold + TD3 | 8.803723 | 3.212699 |
| PID–Refined Hold without actor | 8.803723 | 3.212619 |

Historical evaluation only, as reported in the original Drive README. No new training or independent test is claimed.

## Limitations

The normal PID follows recorded valve requests during preparation, whereas learned controllers can act during preparation; the matched PID achieves the same comfort duration as Refined Hold. Therefore improvements against normal PID are confounded. The actor ablation does not demonstrate an additional TD3 benefit in Refined Hold. The energy proxy is not kWh. The independent TEST remains closed. No physical deployment, generalization, stability or safety guarantee is established.

## Contact and citation

Imad Maalouf — imadmaalouf02@gmail.com — https://github.com/imadmlf

Cite this repository as research software; no DOI or publication status is asserted.
