# PIRL-TC — Predictive Information Authority

**Paper 1 with PID · Aalborg Room D · Research code**

This repository studies when future information deserves to change the action of a thermal controller. It combines a classical PID reference with bounded residual reinforcement learning, semantic forecasting, uncertainty-aware predictive authority, value of information (VoI), and physically actionable predictive decisions. Its scope is exclusively Paper 1 with PID; Paper 2 and independent experimental campaigns are excluded.

**Author:** Imad Maalouf · [Email](mailto:imadmaalouf02@gmail.com) · [GitHub @imadmlf](https://github.com/imadmlf)

> Migration status: in progress. The historical reference is REV4 (28 November 2026), with numerical results inherited from REV3. This initial repository is not yet a verified runnable release. See the migration inventory and validation notes once available.

## Global scientific architecture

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

Conceptual synthesis of the research trajectory; not all experimental variants use all blocks.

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
