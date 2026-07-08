# MiniParT Three-Class Jet Classifier — Autonomous Agent Study

This repository is a **demonstration of an AI coding agent performing an end-to-end
high-energy-physics analysis autonomously**. A physicist provided a single natural-language
specification; the entire implementation, execution, and reporting below were produced by
**Claude Code** without further human intervention.

The physics task: build a compact ParticleTransformer-inspired (*MiniParT*) classifier that
separates three event classes from CMS 2016 UL NanoAODSIM samples —
`ttH(bb)` (label 0), `ttH(cc)` (label 1), and QCD multijet (label 2) — using **only
kinematic and jet-composition variables, with no b/c-tagging discriminants**, and to quantify
whether pairwise (dijet) interaction features improve discrimination.

> The analytical / physics conclusions are contained in the generated report
> [`report.pdf`](report.pdf). This README documents only the **process and the technical
> deliverables**.

---

## 1. What was requested

The physicist supplied a detailed 7-step brief:

- **Step 0** — Load jets from NanoAOD branches; select the two leading AK4 jets per event
  (`pt > 30 GeV`, `|eta| < 2.4`, tight jet ID); assign truth labels; balance classes; apply
  a fixed 70/15/15 stratified split with seeds `{0, 1, 7, 42, 123}`.
- **Step 1** — Engineer a 20-dimensional node feature set (10 features × 2 jets):
  kinematics, jet composition/substructure, pile-up, and a charge proxy.
- **Step 2** — Engineer a 9-dimensional pairwise (dijet) feature set: four ParT-inspired
  logarithmic interaction terms plus five directly interpretable dijet quantities.
- **Step 3** — Train four model variants of a `[128, 64, 32]` GELU MLP: node-only (V1),
  pairwise concatenation (V2), pairwise additive attention bias (V3), and both (V4).
- **Step 4** — Leave-one-out feature ablation on V2.
- **Step 5** — Flavour-separation (Hbb-vs-Hcc) and topology-separation (Signal-vs-QCD) AUCs.
- **Step 6** — Produce, per variant, a multi-class ROC and a normalized confusion matrix,
  plus a summary comparison figure.
- **Step 7** — Print structured written conclusions.

Hard constraints: no tagger branches as inputs; all preprocessing fit on training data only;
`uproot` + `numpy`/`pandas` + `torch` + `sklearn` + `matplotlib`; a single runnable script;
all random sources seeded.

---

## 2. What the agent did autonomously

Working from the brief alone, Claude Code:

1. **Provisioned the environment** — created a `uv` virtual environment and installed
   `uproot`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `torch`.
2. **Inspected the data** — located the three ROOT datasets on disk, confirmed the required
   `Jet_*` branches exist, and identified each sample from its file-index metadata.
3. **Implemented the full pipeline** in [`mini_model_study.py`](mini_model_study.py):
   ROOT reading with jet selection, node + pairwise feature engineering (including 4-vector
   reconstruction for the ParT-inspired interaction terms), train/val/test splitting and
   train-only standard scaling, the four MLP variants (including the learned additive-bias
   mechanism for V3/V4), a full training loop with cosine annealing and early stopping,
   leave-one-out ablation, flavour/topology AUCs, and all plotting.
4. **Ran the study end-to-end** — read the samples, trained all four variants at the baseline
   seed, and repeated V1/V2 across all five seeds for run-to-run variation.
5. **Generated the deliverables** — the four ROC figures, the four confusion matrices, the
   summary comparison plot, and a machine-readable metrics dump ([`metrics.json`](metrics.json)).
6. **Authored a formal report** — a LaTeX document ([`generate_report.py`](generate_report.py)
   → [`report.tex`](report.tex) → [`report.pdf`](report.pdf)) compiled with `tectonic`,
   embedding the exact numeric results and figures.

No physics interpretation in this file originates from the human; the agent derived the
implementation and the numbers directly from the specification and the data.

---

## 3. Resulting figures

### Variant comparison

![Variant comparison](summary_comparison.png)

### Multi-class ROC curves (one-vs-rest, with AUC)

| Variant 1 — node-only | Variant 2 — node + pairwise (concat) |
|:---:|:---:|
| ![ROC V1](roc_V1.png) | ![ROC V2](roc_V2.png) |
| **Variant 3 — additive attention bias** | **Variant 4 — concat + bias** |
| ![ROC V3](roc_V3.png) | ![ROC V4](roc_V4.png) |

### Normalized confusion matrices (row-normalized, %)

| Variant 1 — node-only | Variant 2 — node + pairwise (concat) |
|:---:|:---:|
| ![CM V1](cm_V1.png) | ![CM V2](cm_V2.png) |
| **Variant 3 — additive attention bias** | **Variant 4 — concat + bias** |
| ![CM V3](cm_V3.png) | ![CM V4](cm_V4.png) |

---

## 4. Repository structure

| Path | Description |
|---|---|
| `mini_model_study.py` | Full self-contained pipeline (data → features → 4 variants → ablation → plots → PDF). |
| `export_metrics.py` | Re-runs the four variants from cached features and writes exact metrics to `metrics.json`. |
| `generate_report.py` | Builds the LaTeX report (`report.tex`) from `metrics.json` and the figures. |
| `report.tex`, `report.pdf` | Formal report source and compiled PDF (contains the analysis). |
| `MiniParT_report.pdf` | Auto-generated matplotlib report produced directly by the pipeline. |
| `metrics.json` | Exact per-variant metrics, confusion matrices, and full ablation table. |
| `roc_V{1..4}.png`, `cm_V{1..4}.png`, `summary_comparison.png` | Generated figures. |
| `data/` | Input NanoAODSIM ROOT files (not versioned; see `.gitignore`). |

---

## 5. Reproduction

```bash
# 1. Environment
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install uproot numpy pandas scikit-learn matplotlib torch

# 2. Run the full study (reads data/, writes all PNGs + MiniParT_report.pdf)
python mini_model_study.py

# 3. Export exact metrics and rebuild the formal LaTeX report
python export_metrics.py
python generate_report.py
tectonic report.tex        # -> report.pdf
```

The pipeline caches the engineered features to `features_cache.npz` on the first run, so
subsequent runs skip the multi-gigabyte ROOT reading.

### Configuration

Key knobs live at the top of `mini_model_study.py`: `BASE_SEED`, `EXTRA_SEEDS`,
`MAX_KEEP_PER_CLASS` (events read per class before balancing), `EPOCHS`, `BATCH`, and
`PATIENCE`. Dataset-folder → label mapping is set in `DATASETS`.

---

*Generated as a demonstration that autonomous coding agents can carry out reproducible
data-analysis workflows to assist physicists.*
