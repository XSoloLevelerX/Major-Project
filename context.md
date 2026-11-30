# context.md — ASD Classification from Brain Connectivity using Graph Neural Networks

**Group:** Major_Group ID_26271 · B.Tech CSE Semester 7, Punjab Engineering College, Chandigarh
**Mentor:** Prof. Amandeep Kaur
**Team:** Amartya (23103008), Gurnoor (23103013), Bhavya Pratap Singh (23103045), Navya (23103055)
**Written:** 30 November 2026, on Amartya's machine, inside the repository.

> **What this file is.** The merged handoff context for whoever writes the final report. It
> combines two records that were previously separate:
>
> 1. **The design record** — the claude.ai scoping sessions S1–S6 (31 Aug → 7 Sep 2026): topic
>    choice, framing, every design decision and the reasoning, the council review. Source file:
>    `claudechat.md` (a context document generated in claude.ai without repository access).
> 2. **The implementation record** — what was actually built and run, verified against the code,
>    git history and the surviving Claude Code session. Source file: `CONTEXT-AMARTYA.md`.
>
> **Scope:** this covers the project from its start through **Amartya's** implementation work
> (codebase, data, September pilot experiments) and the 20–30 Nov Claude Code session.
> **Bhavya's part** (M8 baselines on 11 Oct, the 12 Oct mid-sem deck, M9–M14 runs in `8f9740e`)
> should be appended as Part 2 by Bhavya's own Claude Code session. Facts about Part 2 appear here
> only where they are needed to explain Part 1.
>
> **Rule for conflicts:** for *what exists and what it does*, the code wins. For *what was intended
> and why*, the design record wins. Every place the two disagree is listed in §23.

## How to read the labels

| Label | Meaning |
|---|---|
| **[Verified]** | Read in the code / git, or run on 30 Nov 2026 and the output seen. |
| **[Design: Sx, date]** | Decided or discussed in claude.ai scoping session Sx (see §22.1). Source: `claudechat.md`. |
| **[Doc: file]** | Written at the time in a project document (Scope, Coding Spec, `presentation/*.md`, Council Review, `CLAUDE.md`). These were produced inside the lost Claude Code sessions and are the best surviving record of them. |
| **[Session: 2026-11-xx]** | Observed in Claude Code session `aae8e1f5…` on this Mac (20–30 Nov). |
| **[Inferred]** | Best reconstruction; reason given. Confirm before quoting. |
| **[Unknown — ask]** | Not established. Collected in §20. |

---

## Table of contents

0. Source inventory · 1. Executive summary · 2. Goals & scope · 3. Status at a glance ·
4. Tech stack · 5. Architecture · 6. Codebase walkthrough · 7. Data · 8. Decision log ·
9. Timeline · 10. Tried and failed · 11. Known bugs · 12. Limitations · 13. Technical debt ·
14. Testing & results · 15. Setup & running · 16. Dependencies · 17. Security & privacy ·
18. Future work · 19. Report material · 20. Open questions · 21. Glossary · 22. Chat history digest ·
23. Design vs implementation — contradictions · Coverage check

---

## 0. Source inventory

### 0.1 Chat sessions

| Session | Tool | Dates | Available? | Used as |
|---|---|---|---|---|
| S0 Topic selection | claude.ai | ~Aug 2026 | Summary in `claudechat.md` | Design record |
| S1 Scope definition | claude.ai | 31 Aug | Summary in `claudechat.md` | Design record |
| S2 Engineering spec | claude.ai | 31 Aug | Summary + full output (`ASD-GNN-Coding-Spec.md` in git `57d9847`) | Design record |
| S3 Dataset specification | claude.ai | 5 Sep | Summary only (outputs `Dataset-Guide`, `Link-Directory` deleted, never read) | Design record |
| S4 Claude Code prompts | claude.ai | 5 Sep | Summary only (`ASD-GNN-ClaudeCode-Prompts.md` deleted, never read) | Design record |
| S5 Document production | claude.ai | 7 Sep | Summary (outputs .docx / .pptx deleted, never read) | Design record |
| S6 Council review | claude.ai | 7 Sep | Summary + full text (`Info/Council-Review.md`, read 20 Nov) | Design record |
| Build sessions (codebase, pilot, presentation pack) | **Claude Code**, Claude Sonnet 5 | ~31 Aug → ~10 Sep | **Transcripts gone** (not in `~/.claude/projects/`; likely 30-day retention). Outputs survive: commits `57d9847`, `8e18375` (both `Co-Authored-By: Claude Sonnet 5`) and `presentation/*.md` in git | Implementation record |
| `aae8e1f5-b6d7-4911-b2b1-e88aadabbbd0` | Claude Code | 20 → 30 Nov | **Available** | §22.3 |

### 0.2 Documents

| Document | Location now | Read |
|---|---|---|
| `ASD-GNN-Major-Project-Scope.md`, `ASD-GNN-Coding-Spec.md` | git `57d9847` only | ✅ |
| `presentation/PIPELINE-STATUS.md`, `RESULTS-SNAPSHOT.md`, `SLIDES.md`, `PLOT-PROMPT.md`, `README.md` (3–4 Sep) | git `57d9847` only | ✅ |
| `Info/Council-Review.md` | deleted from disk 30 Nov; text in session transcript | ✅ |
| `asd-gnn/CLAUDE.md` (5 Sep conventions) | deleted from disk; text in session transcript | ✅ |
| `Info/ASD-GNN-ClaudeCode-Prompts.md`, `-Dataset-Guide.md`, `-Link-Directory.md`, `-Project-Deck.pptx` (24 slides), `-Project-Scope.docx` (23 pages) | **deleted from disk 30 Nov 18:03**, never committed, never opened | ❌ |
| `claudechat.md`, `CONTEXT-AMARTYA.md` | repo root (untracked) | ✅ — merged into this file |

> ⚠️ On 30 Nov at 18:03 the untracked `Info/*`, `presentation/*`, root Scope/Spec copies,
> `asd-gnn/CLAUDE.md`, `asd-gnn/context.md`, `asd-gnn/GNN-plan.md` and the uncommitted September
> code changes disappeared from disk. If not deliberate, check Trash / iCloud *Recently Deleted*.

---

## 1. Executive summary

The project classifies Autism Spectrum Disorder (ASD) vs typical controls (TC) from resting-state
fMRI, representing each brain as a graph (regions = nodes, functional coupling = weighted edges)
and learning with Graph Neural Networks, on the public multi-site **ABIDE I** dataset.

It is deliberately **not** framed as "a better ASD classifier" — that topic is saturated, with
published GNN results of 65–90% under random k-fold. It is framed around a documented weakness in
that literature: random k-fold lets scans from the same scanner site appear in both training and
test folds, so models can exploit scanner signatures; under **leave-one-site-out (LOSO)**,
published classical-ML accuracies fall to ~51–56%. The contribution is a **leakage-audited,
dual-protocol benchmark** plus a **hybrid brain-graph → population-graph architecture with
adversarial site-invariance**. Because the primary question is about the evaluation protocol, the
project produces a publishable result whether the proposed model wins or loses
**[Design: S1, 31 Aug]**.

**What was built (Amartya, 31 Aug → 5 Sep):** the entire `asd-gnn` codebase — 2,891 lines of
library code, 1,076 lines of tests (85 test cases, incl. a 14-test leakage suite), 902 lines of
scripts, 43 config files, CI, Makefile, generated results notebook — committed in `57d9847`
**[Verified]**. ABIDE I was downloaded (871 subjects) and a **36-run pilot grid** covering every
model family, plus a **28-run atlas pilot**, was run; this surfaced and fixed **6 bugs** (three of
which had silently corrupted headline numbers). Pilot finding: **no GNN beat the full-matrix models;
best 0.674 balanced accuracy k-fold (SVM), 0.643 LOSO (MLP)** — on an exploratory 1-seed run
**[Doc: RESULTS-SNAPSHOT]**. Since that commit, no file in `src/`, `tests/`, `configs/`, CI or
scripts `00`–`06` has changed **[Verified]**; later work (Bhavya) added scripts, notebooks, README
and results on top. The 12 Oct mid-sem presented M8 baselines on an 846-subject cohort (logistic
regression 64.7% k-fold / 64.5% LOSO).

---

## 2. Goals & scope

### 2.1 Topic selection **[Design: S0, ~Aug 2026]**

Three candidates brainstormed under Prof. Kaur's research areas:
1. **ASD classification from brain connectivity using GNNs on ABIDE** — **selected**: strongest
   overlap with the mentor's named areas, an active literature to benchmark against, no clinical
   data sourcing.
2. Healthcare knowledge graph for autism symptom–intervention mapping (GNN link prediction) —
   rejected: less direct literature to benchmark against.
3. Neuromorphic spiking neural network for eye-gaze / facial-expression ASD screening — rejected:
   would require sourcing our own data.

### 2.2 Aim (final wording) **[Design: S1 31 Aug, refined S6 7 Sep]**

> To determine how much of the reported performance of graph neural networks on ASD
> classification survives rigorous, leakage-free, cross-site evaluation — and to design an
> architecture that optimises for cross-site generalisation rather than leaderboard position.

### 2.3 Objectives **[Design: S1]**

1. Reproducible, leakage-audited pipeline from ABIDE ROI time series to graphs, across three atlases and three connectivity measures.
2. Benchmark four classical baselines, two deep non-graph baselines and six GNN architectures under matched k-fold and LOSO with shared, published splits.
3. Design and evaluate a hybrid brain-graph → population-graph architecture with an adversarial site-invariance objective.
4. Quantify what harmonisation (ComBat, adversarial) contributes to cross-site generalisation.
5. Region-level interpretability validated against ASD literature and ADOS severity.
6. Open, reproducible codebase and a research paper.

### 2.4 Research questions and pre-stated hypotheses **[Design: S1]**

| ID | Question | Hypothesis stated in advance | What the pilot showed (§14) |
|---|---|---|---|
| RQ1 | How much GNN advantage over classical ML survives LOSO? | GNNs beat SVM by 3–8 pts under k-fold; < 3 under LOSO | **Refuted** — no GNN beat SVM even under k-fold |
| RQ2 | Brain vs population vs hybrid? | Hybrid beats both parents | Partial — hybrid beat its encoder, not SVM |
| RQ3 | Multi-atlas fusion vs best single atlas? | +2–4 pts, about half explained by ensembling alone | Not tested (single-atlas runs only; CC200 best for SVM) |
| RQ4 | Does harmonisation recover LOSO, at what cost? | ComBat improves LOSO, slightly hurts k-fold; adversarial generalises better | ComBat **hurt** LOSO under every policy; adversarial never swept |
| RQ5 | Do salient regions match the literature and severity? | Attention on DMN, temporal, cerebellar regions above chance | Not testable on CC200 (no labels/coords) |

Recorded reasoning for stating hypotheses up front: *"being wrong about them is publishable;
having no stated position is not."*

### 2.5 In scope / descoped **[Design: S1, S3]**

In scope: ABIDE I PCP derivatives (ABIDE II optional); resting-state FC only; binary ASD vs TC,
ADOS regression as auxiliary head; single-GPU (Colab T4 class).

| Cut | Reason |
|---|---|
| Raw NIfTI preprocessing (fMRIPrep / C-PAC) | Use PCP derivatives: standardisation, comparability, removes a fragile compute-heavy stage (~2 months saved) |
| Voxel-level 3D CNNs; dynamic / sliding-window FC | Future work |
| New human data | Avoids ethics clearance |
| Clinical deployment / diagnostic claims | Research prototype only |
| ABIDE II external validation | **First on the cut list** — no PCP-equivalent release exists for ABIDE II, so it needs our own preprocessing (days of compute) |
| Graph Transformer | **Second on the cut list** |

### 2.6 The protected core — never cut **[Design: S1]**

Phase 1 (baselines + evaluation harness), the leakage test suite, and the LOSO protocol. *"Those
are the project."*

### 2.7 The build plan: 14 gated milestones **[Design: S2; Doc: Coding-Spec §6]**

M1 skeleton/CI → M2 download+phenotype → M3 time series+QC → M4 connectivity+round-trip → M5
splits → M6 metrics → **M7 leakage suite** (before any result, "not negotiable" — writing leakage
tests after seeing results means being emotionally invested in numbers that may be wrong) → M8
classical baselines → M9 brain graphs → M10 GCN+GAT → M11 population graph → M12 zoo+ablations →
M13 ComBat+adversarial hybrid → M14 explainability+stats+figures. A team that runs out of time
still has a complete, defensible project at whatever gate it stopped.

---

## 3. Status at a glance (as of Amartya's commit `8e18375`, re-verified 30 Nov)

| Module / item | Status | Note |
|---|---|---|
| `data/download.py`, `scripts/00` | ✅ Done | Retry loop; ABIDE fetched 4 Sep (871 files, ~55 min) |
| `data/phenotype.py` + cohort report | ✅ Done | 8 columns committed; extended severity/QA version implemented 5 Sep but **never committed, now lost** (§22.3) |
| `data/timeseries.py` QC | ✅ Done | min-timepoints, non-finite, optional FD cut, global constant-ROI drop |
| `data/connectivity.py` | ✅ Done | Fold-safe transformer; correlation/partial/tangent/covariance/precision |
| `train/splits.py` | ✅ Done | Cache written but **not read** by `run_cv` (B3) |
| `train/metrics.py`, `stats/*` | ✅ Done | Bal. acc., AUC=None for single-class folds; DeLong, Nadeau–Bengio, Holm, permutation |
| `tests/test_no_leakage.py` | ✅ **Real, not trivial**: 14 tests incl. `.fit()` spying, label shuffle → chance, scaler-means-differ, ComBat train-only | Answers the council review's biggest worry |
| `models/classical.py` | ✅ Done | SVM, RBF-SVM, ridge, **logreg**, RF, MLP inside one `Pipeline` |
| `data/graphs_brain.py` | ✅ Done | topk/knn/threshold/dense; \|w\| threshold, signed `edge_attr` |
| `models/gnn_graph.py` | ✅ Done | GCN/GAT/GIN/SAGE/Cheb/Transformer; `return_attention` plumbed. Transformer **never run** |
| Edge-free control `mlp_graph` | ⚠️ Weak | Mean-pools raw features → unfair control (B5) |
| `data/graphs_pop.py`, `models/gnn_pop.py` | ⚠️ Done, results at chance | Unscaled node features suspected (B6) |
| `models/braincnn.py` | ⚠️ Done | No early stopping; pilot at 30 epochs |
| `harmonize/combat.py` | ✅ Done — **native implementation**, not neuroHarmonize | 3 declared unseen-site policies |
| Hybrid (`scripts/06_hybrid.py`) | ✅ Stage-wise run; end-to-end + GRL implemented, **not swept** | `HybridModel` class unused by the script |
| Explainability (`explain/`, `scripts/05`) | ✅ 5-fold GAT pilot | CC200 unlabeled → no anatomical claims; label-shift bug (B7) |
| GNNExplainer, Yeo-7, enrichment, permutation test, glass-brain | 🟡 Implemented, never called | |
| Tables / figures / results notebook | ✅ Done | After the three "model-name-as-key" fixes |
| Hydra config system | ❌ Scaffolded, **not wired** | No code reads any YAML |
| Weights & Biases | ❌ Not used | One JSON per run instead |
| ABIDE II | ❌ Not started | `configs/protocol/abide2.yaml` only |
| Nested hyperparameter search | ❌ Not implemented | Fixed defaults everywhere |
| Demo app (Streamlit/Gradio) | ❌ Not built | |
| Pilot grid (36 runs) + atlas pilot (28 runs) | ✅ Run 4–5 Sep | 871 cohort, 1 seed — exploratory |
| CI (GitHub Actions) | ✅ Done | lint → leakage suite → tests → smoke → notebook |

### 3.1 Non-code progress

- Scope document (17 → 23 pages, .docx) and deck (20 → 24 slides, .pptx) produced 7 Sep and revised after the council review **[Design: S5–S6]**.
- Presentation pack for a progress review written 3–4 Sep (22 + 8 backup slides) **[Doc: presentation/README.md]**.
- **12 Oct 2026 mid-sem evaluation:** Amartya presented the **features slide** (connectivity features, fold-wise pipeline) and the **leakage-check slide** **[Design record; consistent with the mentor form]**.
- Mentor form (Student Contribution Verification Table): Amartya — *ML Model/Algorithm: connectivity features, train/test splits and leakage checks; contributed to baseline model training*; evidence: Git repo/code, live prototype, dataset.

---

## 4. Tech stack — planned vs actual

| Component | Planned (S2) and why | Actually used |
|---|---|---|
| Python | 3.11 for nilearn/PyG compatibility | 3.11.15 **[Doc: PIPELINE-STATUS]** |
| nilearn | `fetch_abide_pcp` (S3 URLs, caching, phenotype) + `ConnectivityMeasure`; no real alternative | 0.14.0 |
| PyTorch Geometric | Chosen over **DGL**: larger brain-graph ecosystem; BrainGNN and Brain Network Transformer reference code is PyG. Risk flagged: must match torch/CUDA build | 2.8.0.post1 (torch 2.13.0) |
| scikit-learn | `Pipeline` is load-bearing — makes fold-safety structural; CV splitters, baselines, metrics | 1.8.0 |
| Harmonisation | **neuroHarmonize preferred over neuroCombat** (clean `harmonizationLearn` / `harmonizationApply` = fit-on-train-only) | **Neither** — native `ComBatTransformer` with explicit unseen-site policies; neuroCombat/neuroHarmonize only optional extras, not imported **[Verified]** |
| Hydra | "An experiment is a config, never a code edit" | **Not wired**; argparse CLIs **[Verified]** |
| Weights & Biases | Tracking from week 1 | **Not used**; JSON per run |
| pytest | Leakage suite in CI | ✅ |
| numpy / scipy / pandas / matplotlib | — | 2.4.6 / 1.17.1 / 3.0.5 / — |
| uv, ruff, black config, GitHub Actions | — | ✅ |

**Compute plan:** Colab free tier judged sufficient; cost driver is run count, not model size
**[Design: S1]**. **Actual:** everything ran on a MacBook (arm64) CPU; CPU beat MPS for these
small graphs (GCN 0.64 vs 1.55 s/epoch, measured 27 Nov) **[Session: 2026-11-27]**.

---

## 5. Architecture

### 5.1 Pipeline as implemented

```mermaid
flowchart TD
    A[ABIDE-I PCP on public S3<br/>CPAC · filt_noglobal · rois_cc200] -->|00_download.py| B[data/raw/*.1D + phenotype CSV]
    B -->|phenotype.load_phenotype<br/>y = DX_GROUP==1 exactly once| C[pheno · index SUB_ID]
    B -->|timeseries.load_timeseries| D[ts_dict SUB_ID→T×R]
    C & D -->|qc_filter: min timepoints,<br/>constant ROIs dropped globally| E[QC cohort + dropped.json, cohort.json]
    E -->|01_build_features.py| F[ts cache .npz · pheno csv · splits.json]
    F -->|02_run_experiment.py → run_cv| G{each fold:<br/>fit on TRAIN only}
    G --> H1[Classical Pipeline<br/>Connectivity→Scaler→SelectKBest→clf]
    G --> H2[Connectivity fit on train → matrices]
    H2 -.optional.-> CB[ComBat fit on train sites]
    H2 --> I1[Brain graphs → BrainGNN / edge-free]
    H2 --> I2[Population graph → PopulationGNN]
    H2 --> I3[BrainNetCNN]
    G --> J[06_hybrid: encoder → embeddings → pop GNN → optional GRL]
    G --> K[05_explain: attention / IG per fold → stability]
    H1 & I1 & I2 & I3 & J --> R[results/runs/run_id.json<br/>config · git commit · seed ·<br/>per-fold metrics · y_true · y_prob · sub_ids]
    R --> T[03_aggregate: tables + DeLong/t-test/Holm]
    R --> FIG[04_make_figures: ROC/PR, k-fold vs LOSO, per-site]
    R --> NB[results.ipynb — view only]
    style G fill:#e6f3ff
    style H2 fill:#ffe6e6
    style CB fill:#ffe6e6
```

Red nodes = the leakage-critical boundary: everything fitted must see training data only
**[Design: S2; Verified in cv.py]**.

### 5.2 The hybrid (the intended contribution) **[Design: S1]**

```mermaid
flowchart LR
    A[One subject's brain graph<br/>179 regions after QC] --> B[GNN encoder]
    B --> C[subject embedding<br/>pooled hidden, 64-d]
    C --> D[Population graph<br/>subjects linked by sex, age, optional site,<br/>× feature similarity]
    D --> E[ASD vs control]
    C -.gradient reversal, λ ramped.-> F[Site discriminator]
```

The gradient-reversal layer trains the encoder to make hospital identification impossible, so the
embedding carries biology rather than scanner fingerprint. **Mandatory build order:** encoder alone
→ freeze, dump embeddings → population GNN → only then end-to-end — *"debugging a broken end-to-end
hybrid with an adversarial head attached is a week the timeline does not contain"* **[Design: S1]**.
Implemented exactly in this order in `scripts/06_hybrid.py` (stages 1–4) **[Verified]**.

### 5.3 Data contracts (the only five shapes between modules) **[Design: S2; Verified]**

`pheno` (DataFrame by `SUB_ID`: `FILE_ID, SITE_ID, y, age, sex, fiq, eye, mean_fd, site_code`) ·
`ts_dict` (`SUB_ID → (T,R)` float32, T varies by site) · `conn` (N,R,R, symmetric, diag 0) ·
`X` (N, R(R−1)/2 upper triangle — **15,931** for CC200 after QC, not the planned 19,900) ·
`graphs` (list of PyG `Data`). `y`: 1 = ASD, 0 = TC.

---

## 6. Codebase walkthrough (Amartya's commit `57d9847`, unchanged since in these folders)

### 6.1 `src/asdgnn/data/`

| File | What it does | Decisions worth knowing |
|---|---|---|
| `download.py` | `fetch()` wraps `fetch_abide_pcp(derivatives=[f"rois_{atlas}"])`, 5 retries with backoff; `local_paths()`; `file_id_from_path()` | Always passes `derivatives` (nilearn's default is `func_preproc`: 30–200 MB/subject, ~90–170 GB total, useless here) **[Design: S3]** |
| `phenotype.py` | `load_phenotype()`, `cohort_report()` | `-9999` → NaN on load (else "spectacular and entirely fictitious" severity correlations **[Design: S3]**); drop `no_filename` rows; `y` once; `site_code`; dedupe SUB_IDs |
| `timeseries.py` | `load_timeseries`, `qc_filter`, `stack_aligned` | Drop subjects < `min_timepoints` (default 100) or non-finite; optional `max_mean_fd` (default None — motion **reported, not excluded** **[Design: D15]**); drop ROIs constant in **any** subject globally; log to `dropped.json` |
| `connectivity.py` | `ConnectivityTransformer`, `matrix_to_vec`, `vec_to_matrix`, `vec_index_to_roi_pair` | **Leakage-critical.** `fit()` on train only, records `n_fit_samples_`. Vectorises the **upper** triangle itself because nilearn's vectoriser uses the lower one (silent transposition otherwise). Fisher-z for correlation only |
| `cache.py` | `.npz` cache; refuses to cache fold-dependent kinds without a fold hash | Stateless Pearson is safe to cache; tangent/partial are not **[Design: S2]** |
| `loading.py` | `load_cohort()` shared by scripts | |
| `synthetic.py` | Fake cohort with variable T, site effects, weak planted signal | Tests and `make smoke` need no download |
| `graphs_brain.py` | Adjacency mask, node features, `build_brain_graphs`, `mean_degree` | Threshold on \|w\|, signed weight in `edge_attr` **[Design: D13]**; `site`/`sub_id` as int tensors |
| `graphs_pop.py` | Similarity, phenotypic affinity, kNN sparsify, population graph, `reduce_features` | `A_ij = |sim| × (1[sex] + 1[site] + 1[|Δage|<2])`, kNN 10; reducer fit on train rows; logs isolated test nodes |

### 6.2 Other packages

- `harmonize/combat.py` — native ComBat (covariates age, sex, diagnosis; EB shrinkage), unseen-site policies `passthrough` / `transductive` / `reference`; test diagnosis zeroed before the covariate model (`train/cv._harmonize`).
- `models/` — `classical.py` (Pipeline: Connectivity → StandardScaler → SelectKBest(f_classif, 2000) → clf), `gnn_graph.py` (`BrainGNN`: projection → n×[conv→BatchNorm→ReLU→dropout] → pool → head; `MLPBaseline`), `gnn_pop.py` (`PopulationGNN`, `GradientReversal`, `SiteDiscriminator`), `hybrid.py` (`HybridModel`, `adv_lambda_schedule` ramp over 30% of epochs), `braincnn.py` (E2E×2 → E2N → N2G), `registry.py`.
- `train/` — `splits.py` (StratifiedKFold on **y** — StratifiedGroupKFold would be LOSO; LeaveOneGroupOut on SITE_ID; `inner_val_split` from train only; `underpowered_folds` n<20; cache/load), `cv.py` (`run_cv`: per-fold fitting, run JSON with probabilities and sub_ids), `loop.py` (Adam, class-weighted CE, ReduceLROnPlateau, clip 5, early stop on **validation AUC**, patience 20, min 30 epochs, seeded loader), `metrics.py`.
- `stats/` — `delong.py`, `corrected_ttest.py` (+ Holm), `permutation.py` ((r+1)/(n+1)), `pairing.py` (pairs by subject ID; default-config runs only; refuses mismatched folds/labels).
- `explain/` — `saliency.py` (GAT attention by **source** node — destination aggregation is constant 1.0 by softmax; IG; GNNExplainer; `aggregate_across_folds`; `rank_stability`), `roi_mapping.py` (`roi_to_labels(kept_rois)`, Yeo-7, enrichment test).
- `viz/` — `tables.py` (`CONFIG_KEYS`), `curves.py`, `connectome.py`, `brains.py`. `utils/` — config hash, git commit, seeding, JSON writer.

### 6.3 Scripts, notebook, configs, tests, CI

| Path | Purpose |
|---|---|
| `00_download.py` | fetch + cohort report |
| `01_build_features.py` | load → QC → cache → shared splits (`--min-timepoints`, default 100) |
| `02_run_experiment.py` | one config → one run JSON; `--sanity` (label shuffle, real labels, sex control, site control, fit size); `--gnn-sanity` (degree, random features, edge-free); `CONN_ALIASES` |
| `03_aggregate_results.py` / `04_make_figures.py` | tables + stats / figures from `results/runs/*.json` |
| `05_explain.py` / `06_hybrid.py` | explainability with stability / staged hybrid |
| `notebooks/build_results_notebook.py` → `results.ipynb` | generated, view-only |
| `configs/` (43 YAML incl. Hydra multirun sweeps e01–e12) | **not read by code** |
| `tests/` (10 files) | §14.1 |
| `.github/workflows/ci.yml` | CPU torch + PyG → ruff → **leakage suite as its own step** → full suite → `make smoke` → notebook → upload artefacts |
| `Makefile` | `setup data features test leak sanity baselines graphs hybrid explain grid tables figures paper notebook smoke clean lint` |

Planned scale 3,500–4,000 lines **[Design: S2]**; actual ~2,900 src + 1,100 tests + 900 scripts **[Verified]**.

---

## 7. Data

### 7.1 Source and configuration **[Design: S3; Verified]**

ABIDE I via the Preprocessed Connectomes Project, public S3 over plain HTTP — no registration,
no data-use agreement, no ethics clearance for secondary analysis.

| Parameter | Value | Rationale |
|---|---|---|
| Pipeline | `cpac` | Most reported in the GNN literature → comparability |
| Strategy | `filt_noglobal` (0.01–0.1 Hz, no GSR) | Field standard; GSR contested |
| `quality_checked` | True | Canonical 871-subject cohort |
| Atlases | **Planned:** CC200 (primary), AAL (readable names), HO (cross-check). **Actually fetched:** CC200, AAL, HO **and CC400** | |

**Rejected acquisition routes [Design: S3–S4]:** browser automation (ABIDE is public HTTP with no
login/CAPTCHA — an agent would be slower, flakier, non-resumable); **Kaggle copies** (unknown
pipeline/atlas provenance, some strip `SITE_ID`, which kills LOSO — rule: *"if you cannot name the
pipeline and strategy that produced a file, do not use that file"*). Three routes documented:
nilearn, direct S3, official downloader.

### 7.2 Expected vs actual cohort

| Property | Expected (S3) | Actual — 871 build (`--min-timepoints 70`, 4 Sep) | Actual — 846 build (default 100; used for M8) |
|---|---|---|---|
| Subjects | ~871 | **871** | **846** (all 25 OHSU dropped: 78-TR scans) |
| ASD / TC | ~403 / ~468 | 403 / 468 | 391 / 455 |
| Sites | 17 | **20** SITE_ID labels (LEUVEN, UCLA, UM split in two; 24 download folders) | **19** |
| Male | ~85% | 83.5% | 83.0% |
| Age | ~6–64 | 6.5–58.0 (16.9 ± 7.6) | 6.5–58.0 (17.1 ± 7.6) |
| Mean FD ASD / TC | ASD higher | 0.126 / 0.094 | 0.128 / 0.093 |
| ROIs | 200 | **179** (21 constant parcels dropped) | 179 (same 21) |
| Features | 19,900 | **15,931** | 15,931 |
| Download | 1.5–2.6 GB (3 atlases) | ~350 MB for CC200, ~55 min | — |

Sources: **[Doc: PIPELINE-STATUS §3]**, **[Verified: results/qc/*.json]**. Other atlases after QC:
AAL 97 ROIs, HO 101, CC400 336 (871 subjects, 20 folds) **[Verified]**.

Threshold sensitivity **[Doc: PIPELINE-STATUS §3]**: 70 → 871; 100 → 846; 120 → 727; the
literature's 150 → ~809 **[Design: S6]**.

### 7.3 Data quality issues and handling **[Design: S3; implementation status Verified]**

| Issue | Planned handling | Implemented? |
|---|---|---|
| `-9999` missing sentinel | Replace on load | ✅ |
| Zero-variance ROIs → NaN | Drop globally | ✅ (21 dropped) |
| Variable scan length (78–296) | Never assume fixed T; min threshold | ✅ (threshold choice: §8 D17/D17a) |
| ~85% male | Per-sex metrics; sex only as pop-graph edge, never an input feature | ✅ sex not an input; per-sex metrics ❌ not implemented |
| Motion differs by group | Report; stratified sensitivity; **do not exclude** | ✅ not excluded (`max_mean_fd=None`); stratified analysis ❌ |
| `no_filename` rows | Drop | ✅ |
| Patchy ADOS/SRS (ASD only) | Count non-missing before promising severity analysis | ✅ in the uncommitted 5 Sep `severity_coverage` (now lost) |
| Sites with n < 20 | Flag underpowered, report per-site n | ✅ (CALTECH 15, CMU 11) |
| IQ differs between groups | Named as a shortcut confound | Not controlled |
| CC200 has no names/coordinates in nilearn | (not anticipated) | Blocks RQ5 on CC200 **[Doc: PIPELINE-STATUS §6.1]** |

### 7.4 Storage

Planned ~10 GB working total **[Design: S3]**. Actual: raw `.1D` for four atlases (3,484 files)
plus caches of 61–211 MB per atlas — far smaller, because connectivity is recomputed per fold and
graphs are never cached **[Verified]**. `data/` is gitignored; ABIDE must not be redistributed.

---

## 8. Decision log

Columns: decision · alternatives · reasoning · trade-off · source · **implemented?** · still right?

| # | Decision | Alternatives | Reasoning | Trade-off | Source | Implemented? | Hindsight |
|---|---|---|---|---|---|---|---|
| D0 | Topic: ASD-GNN on ABIDE | KG link prediction; neuromorphic SNN | Mentor overlap, literature, no data sourcing | Saturated topic | S0 | — | ✅ |
| D1 | Frame around evaluation rigour, not architecture novelty | Novel GNN chasing accuracy; replication | Saturated topic; protocol gap documented and under-exploited | Lower headline numbers to defend | S1 | ✅ | ✅ project is fail-safe |
| D2 | PCP derivatives, not raw NIfTI | fMRIPrep/C-PAC ourselves | Reproducibility, comparability | Inherit an unvalidated pipeline | S1 | ✅ | ✅ |
| D3 | cpac + filt_noglobal + quality_checked | CCS/DPARSF/NIAK; GSR; full 1,112 | Most-reported config | Pipeline-specific | S3 | ✅ | ✅ |
| D4 | Three atlases (CC200, AAL, HO) | CC200 only; add CC400 | Single-atlas commitment is a named weakness | 3× features compute | S3 | ✅ + CC400 also run | ✅; CC200 best for SVM |
| D5 | **Dual protocol, always side by side** | k-fold only; LOSO only | k-fold = comparability, LOSO = truth; the gap is the finding | 2× runs | S1 | ✅ every run both | ✅ the spine |
| D6 | All transforms inside sklearn `Pipeline`, fit per fold | Fit once on all data | Leakage structurally impossible | Slower | S1/S2 | ✅ + spying tests | ✅ |
| D7 | Build order classical → brain → population → hybrid | Hybrid first | Each stage gates the next | Contribution arrives late | S1 | ✅ code built in order | ✅ |
| D8 | Hybrid stage-wise before end-to-end | End-to-end first | Debuggability | Stage-wise may underperform | S1 | ✅ stages 1–4 | ✅ |
| D9 | neuroHarmonize over neuroCombat | neuroCombat + FromTraining | Clean learn/apply split | Less cited | S2 | ❌ **native ComBat instead** (also adds 3 explicit LOSO policies) | ✅ native was the better call |
| D10 | Balanced accuracy primary | Raw accuracy | Imbalance; per-site ratios | Harder literature comparison (both reported) | S1 | ✅ | ✅ |
| D11 | Nadeau–Bengio corrected t-test | Plain t-test | Plain test invalid across overlapping folds | Fewer "significant" results | S1 | ✅ + DeLong + Holm | ✅ |
| D12 | Splits generated once, cached, shared | Per-model splits | Valid paired tests | Regenerate if cohort changes | S1/S2 | ⚠️ cached file written but `run_cv` regenerates deterministically (B3) | ✅ intent; fix wiring |
| D13 | Threshold on \|w\|, keep sign in `edge_attr` | Drop negatives; raw threshold | Negative correlations are meaningful | Complexity | S2 | ✅ | ✅ |
| D14 | Drop zero-variance ROIs globally | Per subject; impute | Identical node sets | Lose 21 regions | S2 | ✅ | ✅ |
| D15 | Report motion, don't exclude on it | Exclude high-motion | Exclusion removes more ASD than TC → bias | Live confound | S3 | ✅ (no FD cut used) | ✅ |
| D16 | ABIDE II = stretch, first on cut list | Core deliverable; skip | No PCP release for ABIDE II | Lose strongest evaluation | S3 | ❌ not started | ✅ |
| D17 | **Min scan length 100**, 150 as sensitivity | 150 only; no threshold | Keep headline comparable to the 871 convention while reporting both | Two cohorts | **S6, 7 Sep** | ✅ is the script default | ⚠️ the reasoning was factually wrong: 100 drops all of OHSU → **846**, not 871 |
| D17a | **Min scan length 70** (871, 20 folds), 100 as sensitivity | Default 100 | Keep OHSU (a whole LOSO fold) and the 871 convention | Noisy 78-TR correlations (OHSU scored 0.397 in pilot LOSO) | Claude Code build session, **4–5 Sep** **[Doc: PIPELINE-STATUS; CLAUDE.md]** | ✅ for the pilot only, via CLI flag | ⚠️ **conflicts with D17** — see §23 C1 |
| D18 | Declare the minimum detectable difference (~3 pts at n≈871) up front | Report everything | Prevents mining the ablation grid | Many results "inconclusive" | S6 | Documented only (no MDD computation in code) | ✅ |
| D19 | Plain-language primer + glossary in all documents | Specialist register | 40+ unexplained terms | 17 → 23 pages | S6 | ✅ (docs) | ✅ |
| D20 | Published-baseline table with a **protocol** column | Related-work prose | Sorting by protocol is the argument | Front-loaded survey | S6 | Done later in the literature review (Part 2) | ✅ |
| D21 | Explicit "what we do not claim" statement | Discussion only | Panels include clinicians | — | S6 | ✅ (docs, slides) | ✅ |
| D22 | Vectorise upper triangle ourselves | nilearn vectoriser | nilearn uses the lower triangle → silent transposition | — | Build session | ✅ | ✅ |
| D23 | AUC = None (not 0.5) for single-class LOSO folds | 0.5 | 0.5 drags means toward chance | — | S2 | ✅ | ✅ |
| D24 | Save per-subject probabilities in every run | Metrics only | DeLong needs them | Bigger JSONs | S2 | ✅ | ✅ |
| D25 | Pair statistics by subject ID, default configs only; `CONFIG_KEYS` | Key by model name | Model name not unique (bugs 4–6) | Ablations excluded from model-vs-model tests | Build session 4 Sep | ✅ | ✅ (cohort not yet in the key — B13) |
| D26 | Native ComBat with 3 declared unseen-site policies; zero test diagnosis | Library ComBat | Fit/apply + LOSO policy; labels unknown at test | Own code | Build session | ✅ | ✅ |
| D27 | GAT attention aggregated by source node | Destination | Destination is constant 1.0 | — | Build session | ✅ + regression test | ✅ |
| D28 | Report explanation stability before rankings | Top-k only | Unstable ROI lists are noise | — | S2 | ✅ | ✅ |
| D29 | Synthetic cohort for tests/smoke | Real data in tests | CI without a download | Synthetic ≈ 0.5 must never be quoted | Build session | ✅ | ✅ |
| D30 | Generated, view-only notebook | Hand-edited notebook | Enforces "no pipeline logic in notebooks" | — | S2 | ✅ | ✅ |
| D31 | argparse CLIs instead of Hydra | Hydra (S2) | **Unknown — ask** | Configs decorative | Build session | ✅ argparse | ⚠️ wire or remove `configs/` |
| D32 | JSON per run instead of W&B | W&B (S1) | **Unknown — ask** [Inferred: simpler, offline] | No dashboards | Build session | ✅ | ✅ |
| D33 | Remove Scope/Spec/presentation pack from git (`8e18375`) | Keep versioned | [Inferred: keep repo code-only] | Bug log/pilot analysis only in history | 5 Sep | ✅ | ⚠️ |
| D34 | BrainNetCNN rerun at 30 epochs | 200 epochs (~72 min/fold) | Grid stalled | Not comparable | 4 Sep | ✅ | ⚠️ add early stopping |

### 8.1 Decisions left open at design time, and how they were resolved

| Open in S1–S6 | Resolution in code |
|---|---|
| ComBat under LOSO for an unseen site | **All three options implemented as explicit policies**; pilot ran all three. Result: `passthrough` collapses to exactly 0.500; `transductive` 0.588; `reference` 0.590; all below no ComBat (0.631) |
| Population-graph site term under LOSO | Both variants configured (`population.yaml`, `population_nosite.yaml`; CLI `--pheno-terms`); isolated test nodes logged as a finding |

---

## 9. Timeline

| Date | Phase | What happened | Source |
|---|---|---|---|
| ~Aug 2026 | Topic selection (S0) | Three candidates; ASD-GNN chosen | Design |
| **31 Aug** | Scope (S1) + Engineering spec (S2) | Framing, RQs, hypotheses, 16-week plan, risk register; module contracts, 14 gated milestones, leakage-suite design. `environment.yml`, `.venv` created | Design; file mtimes |
| 31 Aug → 3 Sep | **Codebase built** (Claude Code) | Milestones M1–M7 implemented and tested on the synthetic cohort only | [Doc: PIPELINE-STATUS §3] |
| **3–4 Sep overnight** | Real data + pilot | Environment repaired; ABIDE downloaded (871, ~55 min); cohort built at min-timepoints **70**; **36-run pilot grid**; **6 bugs fixed**; presentation pack written | [Doc: presentation/*] ; run timestamps (git "unknown") |
| **5 Sep 00:44** | `57d9847` first commit | 123 files, 83,083 insertions (incl. 871 `splits.json`, docs, presentation pack) | Verified |
| 5 Sep 01:32 | `8e18375` | Docs and presentation pack removed from version control | Verified |
| 5 Sep | Dataset spec (S3) + Claude Code prompts (S4) in claude.ai; atlas pilot (28 runs on AAL/HO/CC400); uncommitted per-atlas QC/splits, phenotype severity/QA, `func_preproc` guard; `CLAUDE.md` conventions | Design; run JSONs; diff seen 20 Nov |
| 6–10 Sep | CI, configs, tests touched; `Info/` docs added | mtimes |
| **7 Sep** | Document production (S5): 17-page docx, 20-slide deck. **Council review (S6)**: 8 fixes → 23 pages, 24 slides; **D17 min-timepoints 100** | Design |
| ~23 Sep | `presentation/` last modified; "Method Walkthrough" PDF dated 23 Sep exists | mtime; author **Unknown — ask** |
| 11 Oct | Bhavya: M8 baselines on the **846** cohort (`a2847fa`, `b6c6b1c`) | git (Part 2) |
| **12 Oct** | **Mid-sem evaluation.** Amartya: features slide + leakage-check slide | Design record; mentor form |
| 20 Nov | Bhavya: README (`9c924d8`). Claude Code session on this Mac begins | git; §22.3 |
| 26 Nov | Bhavya: M9–M14 runs (`8f9740e`) | git (Part 2) |
| 27–30 Nov | Audit session; this document | §22.3 |

> ⚠️ Sequence oddity **[Inferred]**: S3/S4 (dataset spec, acquisition prompts) are dated 5 Sep in the
> design record, but the code had already downloaded ABIDE and run the pilot on 3–4 Sep and was
> committed at 00:44 on 5 Sep. Either the S3/S4 dates are approximate, or those sessions documented
> after the fact what Claude Code had already done. Ask Amartya.

### 9.1 Abandoned approaches

| Abandoned | Why | Source |
|---|---|---|
| Knowledge-graph link prediction topic | Less literature to benchmark against | S0 |
| Neuromorphic SNN eye-gaze topic | Needs own data | S0 |
| Browser-automation data acquisition | Public HTTP; agent slower and non-resumable | S3/S4 |
| Kaggle ABIDE copies | Unknown provenance; some strip SITE_ID | S3 |
| Hydra config system | Scaffolded, never wired — reason unknown | Verified |
| W&B tracking | Never set up — reason unknown | Verified |
| neuroHarmonize/neuroCombat | Replaced by native ComBat | Verified |
| The 3–4 Sep progress deck (`SLIDES.md`, 871 pilot) | Mid-sem used a new deck on 846 M8 results — reason **Unknown — ask** | Doc |

---

## 10. What was tried and failed

### 10.1 During scoping **[Design: S3]**

| Attempt | Outcome | Lesson |
|---|---|---|
| Finding a single packaged ABIDE download | None exists; ~871 files on S3 | Acquisition requires code |
| Default `fetch_abide_pcp` arguments | Default derivative `func_preproc` = 90–170 GB of useless 4D NIfTI | Always pass `derivatives`, assert against `func_preproc` (committed code passes it; the assertion itself was in the lost 5 Sep diff) |

### 10.2 During implementation — six bugs found by running the full grid (4 Sep) **[Doc: PIPELINE-STATUS §5; fixes Verified in code]**

| # | Bug | Where | Effect | Fix |
|---|---|---|---|---|
| 1 | `--conn partial` crashed | `02_run_experiment.py` | nilearn needs `"partial correlation"` | `CONN_ALIASES` |
| 2 | `--model mlp` crashed | `classical.py` | int `hidden` not iterable | accept int or tuple |
| 3 | `--lambda-adv` silently a no-op without `--end-to-end` | `06_hybrid.py` | λ sweep would look flat → wrong conclusion | startup warning |
| 4 | Tables averaged incomparable runs | `viz/tables.py` | **Headline SVM LOSO shown as 0.577 = mean(0.631, 0.500, 0.588, 0.590)**; ComBat collapse invisible | `CONFIG_KEYS` incl. harmonize + unseen_site |
| 5 | Figures/ROC curves overwrote each other | `04_make_figures.py` | `per_site_svm.png` showed a ComBat run | config slug in filenames; ROC on default config only |
| 6 | All SVM significance tests used the wrong SVM | `stats/pairing.py` | Compared against partial-corr SVM (AUC 0.6125 vs 0.7133) | default configs only; refuse ambiguity; record `compared_runs` |

Also fixed: stale editable install in the uv venv (`ModuleNotFoundError: asdgnn`) → `VIRTUAL_ENV="$PWD/.venv" uv pip install -e . --no-deps`.

**Root cause of 4–6:** *a model name is not a unique key* — with four SVM variants on disk,
`dict[model] = run` keeps whichever sorted last. None of the six was caught by the 85 green tests.

### 10.3 Experimental approaches that did not work (pilot results)

GNNs on top-10% sparsified graphs (0.55–0.60 k-fold) · population GNNs (≈0.51, likely an
implementation issue — B6) · ComBat under LOSO (worse under every policy) · tangent and partial
correlation (below Pearson for SVM) · BrainNetCNN at full budget (too slow without early stopping).
Details in §14.

---

## 11. Known bugs & issues (in Amartya's code, as it stands)

The S2 anticipated-failure table (accuracy > 85% = leakage; stuck at 53% = dense graph; NaN loss =
constant ROI; etc.) is reproduced in §15.3. Actual issues found by reading and running the code:

| # | Sev. | Issue | Where | Evidence | Workaround |
|---|---|---|---|---|---|
| B1 | High | YAML configs never read; Makefile/spec imply config-driven experiments | repo-wide | `grep yaml\|hydra src scripts` → nothing **[Verified]** | Use CLI flags |
| B2 | High | Cohort ambiguity: script default 100 (D17) vs pilot/CLAUDE.md 70 (D17a) | `01_build_features.py` | `make features` → 846 **[Verified 27 Nov]** | Pass `--min-timepoints` explicitly; settle §23 C1 |
| B3 | Med | `run_cv` regenerates splits; `load_splits()` never called | `train/cv.py` | **[Verified]** | Deterministic → identical (folds verified equal to M8 runs, 27 Nov) |
| B4 | Med | CLI default `--n-seeds 1` vs 5 in `protocol/kfold.yaml` and the cache; design asked ≥ 3 seeds | `02_run_experiment.py` | all pilot runs 10 folds | `--n-seeds 5` |
| B5 | Med | Edge-free control mean-pools raw node features first → near-chance, unfair control | `gnn_graph.py::MLPBaseline` | pilot 0.512/0.510 | Same BrainGNN with convs replaced by per-node linear layers **[Session: 2026-11-20]** |
| B6 | Med | Population node features ANOVA-selected but not standardised | `graphs_pop.py::reduce_features` | pop GNNs ≈ 0.51 **[Inferred cause]** | Train-fitted StandardScaler first |
| B7 | Med | `05_explain.py` labels ROIs with `names[:n_rois]`, ignoring `kept_rois` → labels shift after the first dropped parcel | `scripts/05_explain.py` L104–106 | **[Verified]** | pass kept indices |
| B8 | Med | BrainNetCNN: no inner validation / early stopping; ~72 min/fold at 200 epochs | `cv.py::_run_braincnn_fold` | **[Doc]** | reuse `inner_val_split` + patience |
| B9 | Low | `06_hybrid.py` doesn't use `HybridModel`; `--emb-dim` unused; class default `n_sites=17` wrong (script passes real count) | `06_hybrid.py`, `hybrid.py` | **[Verified]** | — |
| B10 | Low | Hybrid/explain default 5 folds, 1 seed → paired t-test vs 10-fold runs refused (correctly) | scripts | **[Doc]** | `--n-splits 10` |
| B11 | Low | "Site control" is **binary PITT-vs-rest** (`site_code == site_code[0]`), not multi-class site prediction; design expected "high AUC" | `02_run_experiment.py` L150 | **[Verified 30 Nov]** | Describe precisely |
| B12 | Low | Doc/code contradictions: k-fold claimed "stratified by site" (code: y only); ROI drop described as "constant across all subjects" (code: any); "three bugs" vs six; synthetic.py "6 GB download" | docs | **[Verified]** | Trust the code |
| B13 | Low | Cohort (n_subjects / min_timepoints) not part of the run identity → 871 and 846 runs of the same config share a run_id and overwrite each other | `utils/hashing`, `viz/tables.py` | pilot IDs `2076bae63db9`, `45933eb39267`, `a687b539cc2b`, `3a4ff8ca0dfd`, `bc288f9a38d0` now hold 846 reruns **[Verified]** | Add cohort to config |

No TODO/FIXME/HACK, skipped tests or commented-out code in `src/`, `scripts/`, `tests/`; the only
broad `except` is the download retry (re-raises on the last attempt) and `git_commit()` →
`"unknown"` **[Verified]**.

### 11.1 The council review's highest-risk item — answered

> *"If `tests/test_no_leakage.py` exists but passes trivially — without actually spying on `fit()`
> call sites and without a label-shuffle test that collapses to chance — the entire contribution
> evaporates."* **[Design: S6]**

**It is real [Verified]:** `test_pipeline_transformers_never_see_test` spies on every `.fit()` in
the pipeline; `test_label_shuffle_collapses_to_chance` runs the full pipeline on shuffled labels;
`test_scaler_stats_differ_across_folds`, `test_connectivity_fit_size`,
`test_tangent_reference_changes_with_fold`, ComBat train-only and test-label-independence tests,
split disjointness and LOSO purity. On real data the full-pipeline label shuffle scored **0.525**
(871 pilot) and **0.505** (846).

---

## 12. Limitations

### 12.1 What it cannot do **[Design: S1/S6]**

| Expectation | Reality |
|---|---|
| "It diagnoses autism" | No. Research prototype; clinical use needs prospective multi-site validation, regulatory approval, much higher sensitivity |
| "It finds the cause" | No. Correlational |
| "It works on any scan" | Needs rs-fMRI through a comparable pipeline and a supported atlas |
| "It works at a new hospital" | That is the open question; pilot LOSO ~0.56–0.64 |
| "Highlighted regions are autism markers" | Group tendencies; on CC200 the regions are not even named |

### 12.2 Data
~83–85% male; research volunteers at academic centres; motion and IQ differ by group; ADOS/SRS
patchy; preprocessing inherited from PCP, not independently validated; only ABIDE I.

### 12.3 Statistical
With ~850–871 subjects, differences under ~3 accuracy points are indistinguishable from noise —
more under LOSO **[Design: S6]**; pilot used 1 seed; LOSO variance is large (sites of 11 to 172).

### 12.4 Methodological
ComBat has no parameters for an unseen LOSO site (all three policies are compromises); population
graph is transductive (test features visible, labels masked); top-10% sparsification discards ~90%
of the matrix; fixed hyperparameters (no nested CV); human-in-the-loop leakage (thresholds chosen
after seeing results) is not testable.

### 12.5 Environment
PyG must match torch build; Colab wipes storage without Drive; **the project lives on an
iCloud-synced Desktop, and offloaded ("dataless") venv files made imports take > 5 min on 27 Nov**
**[Session: 2026-11-27]**.

---

## 13. Shortcomings & technical debt

- Decorative Hydra configs (B1); defaults live in argparse and `loop.DEFAULTS`.
- Implemented, never called by any script: `gnn_explainer_edges`, `assign_yeo_networks`, `enrichment_test`, `label_permutation_test`, `conn_cache_path`/`cached_array`, `connectivity_heatmap`, `group_difference_map`, `top_edges_glass_brain`, `learning_curve`, `null_distribution`, `HybridModel`, `transformer` conv, `svm_rbf` **[Verified]**.
- Planned but not implemented: Hydra, W&B, nested CV, `test_download_counts`, a `--resume` download flag, TopK/SAG pooling, ABIDE II protocol, per-sex metrics, motion-stratified analysis, MDD computation, demo app.
- `environment.yml` lists `neuroCombat`, `hydra-core`, `seaborn` (not needed).
- Test gaps: two same-model runs through `03`/`04` end-to-end; `run_cv` reading cached splits; CLI defaults; fairness of the edge-free control.
- Fragile environment (uv venv without pip; stale editable install; iCloud).

---

## 14. Testing & results

### 14.1 Test suite — re-run 30 Nov 2026 on a clean extract of `8e18375` **[Verified]**

| Command | Result |
|---|---|
| `pytest tests/ -q` | **85 passed**, 3 warnings, 4.8 s |
| `pytest tests/test_no_leakage.py` | **14 passed** |
| `ruff check src tests scripts notebooks` | **All checks passed** |
| `make smoke` | **exit 0, 23 s** — shuffle PASS 0.531; SVM k-fold 0.543 ± 0.044, LOSO 0.478 (≈ 0.5 is correct on synthetic data); explain Spearman 0.869; hybrid 0.537 → 0.530 |

Files: `test_no_leakage.py` (14), `test_splits.py` (7), `test_shapes.py` (12 cases),
`test_graph_builders.py` (9), `test_models.py` (14 cases incl. single-batch overfit, GRL sign,
λ ramp), `test_metrics.py` (10), `test_pairing.py` (8), `test_explain.py` (5), `test_determinism.py` (6).

### 14.2 Sanity gates — planned vs actual

| Check | Expected (S2) | 871 pilot (4 Sep) | 846 cohort (sanity.json) |
|---|---|---|---|
| Label shuffle | ≈ 0.50 | **0.525** ✅ | **0.505** ✅ |
| Real labels (quick SVM) | — | 0.633 | 0.667 |
| Connectivity fit size | < N | 696 / 871 ✅ | 676 / 846 ✅ |
| Single-batch overfit | 1.00 | unit test only (`test_single_batch_overfit`) | — |
| Mean node degree | 10–40 | **17.80** ✅ | 17.80 ✅ |
| Random node features | large drop | 0.500 vs GNN 0.546 | 0.483 vs 0.612 |
| Empty-graph ablation | ≈ MLP | 0.511 vs 0.546 | 0.537 vs 0.612 |
| Sex control | AUC ≥ ~0.80 | **0.579** bal. acc. (well below expectation) | 0.588 |
| Site control (PITT vs rest) | high | **0.673** | 0.638 |

### 14.3 Pilot grid — 871 subjects, CC200, 1 seed (10 folds), LOSO 20 folds, 4 Sep **[Doc: RESULTS-SNAPSHOT; cross-checked against run JSONs 20 Nov]**

**Exploratory, not report-grade.**

| Model | k-fold bal. acc. | LOSO bal. acc. | pooled AUC k / L |
|---|---|---|---|
| SVM (linear) | **0.674 ± 0.060** | 0.631 ± 0.077 | 0.713 / 0.677 |
| MLP | 0.666 ± 0.037 | **0.643 ± 0.085** | 0.735 / 0.713 |
| BrainNetCNN (30 ep) | 0.658 ± 0.077 | 0.639 ± 0.087 | 0.716 / 0.715 |
| Ridge | 0.642 ± 0.067 | 0.589 ± 0.049 | |
| Random forest | 0.622 ± 0.026 | 0.625 ± 0.087 | 0.682 / 0.668 |
| GCN | 0.600 ± 0.053 | 0.560 ± 0.068 | 0.635 / 0.568 |
| Hybrid (stage-wise, 5 folds) | 0.598 ± 0.037 | 0.569 ± 0.088 | |
| ChebNet | 0.597 ± 0.071 | 0.593 ± 0.070 | 0.648 / 0.648 |
| GraphSAGE | 0.596 ± 0.077 | 0.590 ± 0.065 | |
| GIN | 0.581 ± 0.050 | 0.572 ± 0.067 | |
| GAT | 0.552 ± 0.050 | 0.581 ± 0.075 | |
| Population ChebNet | 0.523 ± 0.054 | 0.520 ± 0.071 | |
| Population GCN | 0.514 ± 0.048 | 0.508 ± 0.030 | |
| Edge-free control | 0.513 ± 0.029 | 0.510 ± 0.037 | 0.510 / 0.514 |

- **Connectivity (SVM):** Pearson 0.674/0.631 · tangent 0.626/0.608 · partial 0.575/0.572. Tangent losing when fitted strictly in-fold is consistent with much of its published advantage being leakage (the +4–6 pt effect flagged in S2).
- **ComBat (SVM):** none 0.674/0.631 · ComBat k-fold 0.646 · LOSO passthrough **0.500 ± 0.000** (sens 0, spec 1 in all 20 folds) · transductive 0.588 · reference 0.590.
- **Hybrid attribution:** encoder 0.585/0.538 → +population 0.598/0.569.
- **Per-site LOSO (SVM):** 0.397 (OHSU, 78 TRs) to 0.759 (UCLA_2).
- **Statistics:** DeLong, 871 paired subjects, Holm over 91 comparisons — 47/91 significant (k-fold), 42/91 (LOSO). Full-matrix models (SVM, MLP, BrainNetCNN) mutually indistinguishable; all significantly beat every graph model; ChebNet the only GNN not significantly worse than SVM.
- **Interpretation recorded on 4 Sep:** *"Every model that sees the full connectivity matrix beats every model that sees a thresholded graph."* → H1 refuted; the **edge-density ablation** (5/10/20/50%) is the highest-value next experiment, with the falsifiable prediction that GNN performance rises with density toward BrainNetCNN. **Never run.**
- **Explainability (GAT attention, 5 folds):** fold bal. acc. 0.652/0.515/0.590/0.565/0.604; mean pairwise Spearman **0.961**; 18 ROIs in the top-20 in ≥ 80% of folds; names meaningless on CC200 and affected by B7.

### 14.4 Atlas pilot — 5 Sep, git `8e18375`, 871, 1 seed **[Session: 2026-11-20, read from run JSONs now partly overwritten]**

| Atlas (ROIs) | SVM | Ridge | RF | MLP | ChebNet |
|---|---|---|---|---|---|
| CC200 (179) | 0.674 / 0.631 | 0.642 / 0.589 | 0.622 / 0.625 | 0.666 / 0.642 | 0.597 / 0.593 |
| AAL (97) | 0.612 / 0.605 | 0.578 / 0.589 | 0.593 / 0.599 | 0.638 / 0.623 | 0.556 / 0.566 |
| HO (101) | 0.623 / 0.610 | 0.603 / 0.592 | 0.604 / 0.606 | **0.660 / 0.656** | 0.579 / 0.579 |
| CC400 (336) | 0.632 / 0.592 | 0.608 / 0.607 | 0.594 / 0.610 | 0.650 / 0.601 | — |

### 14.5 Target bands vs outcome

| Protocol | Target (S1) | Alarm | Pilot best |
|---|---|---|---|
| 10-fold | 68–76% acc, AUC 0.72–0.82 | > 85% | 0.674 bal. acc., AUC 0.735 — just under the band |
| LOSO | 58–68% | > 80% | 0.643 — inside the band |
| ABIDE I → II | 60–70% | > 75% | not run |

Recorded position: *"72% under k-fold and 63% under LOSO from an airtight pipeline is a better
paper than 92% from a leaky one."* **[Design: S1]**

### 14.6 Runtimes (real cohort, 4 Sep) **[Doc]**
SVM 10-fold 14 s / LOSO 29 s · GAT 1,120 s / 2,642 s · ChebNet 1,469 s / 2,287 s · tangent SVM
LOSO 573 s · BrainNetCNN ~72 min/fold at 200 epochs.

---

## 15. Setup & running

### 15.1 Commands (as implemented — not the Hydra syntax from S2)

```bash
cd asd-gnn
conda env create -f environment.yml && conda activate asdgnn && pip install -e .
#   or: python -m venv .venv && source .venv/bin/activate && pip install -e ".[torch,dev]"
pytest tests/ -q                          # 85 must pass
pytest tests/test_no_leakage.py -v        # 14 must pass
make smoke                                # synthetic, ~25 s

python scripts/00_download.py --atlas cc200
python scripts/01_build_features.py --atlas cc200 --min-timepoints 100   # 846; use 70 for 871 — decide (§23 C1)
python scripts/02_run_experiment.py --sanity
python scripts/02_run_experiment.py --gnn-sanity
python scripts/02_run_experiment.py --model svm --protocol kfold --n-seeds 5
python scripts/02_run_experiment.py --model gat --protocol loso
python scripts/06_hybrid.py --protocol loso [--end-to-end --lambda-adv 0.3]
python scripts/05_explain.py --model gat --method attention
python scripts/03_aggregate_results.py && python scripts/04_make_figures.py
```

**Environment variables:** none required. `WANDB_API_KEY` was anticipated in the design but W&B is
not used **[Verified]**. No secrets in the repo.

### 15.2 Fragile steps
1. nilearn fetcher stalls → rerun, it resumes (retry loop built in).
2. Colab: point `--data-dir` at Drive.
3. PyG must match torch build.
4. `ModuleNotFoundError: asdgnn` → `VIRTUAL_ENV="$PWD/.venv" uv pip install -e . --no-deps`.
5. iCloud-offloaded venv → recreate a venv outside iCloud (e.g. `~/.venvs/asdgnn`).
6. Always pass `--min-timepoints` and `--n-seeds` explicitly.

### 15.3 Debugging table (anticipated in S2; still accurate)

| Symptom | Most likely cause |
|---|---|
| Accuracy > 85% | Tangent / ComBat / selection fitted outside the fold |
| Stuck near 53% | Graph too dense — print mean degree |
| NaN loss at epoch 1 | Zero-variance ROI or lr too high |
| Train 100% / val 55% | Expected at this N — shrink, regularise |
| Runs differ | Unseeded loader / non-deterministic scatter |
| LOSO std ±20 pts | Tiny sites — report per-site n |
| Population GNN one class under LOSO | Site term isolates the held-out site |
| One-seed win | Not a result — ≥ 3 seeds |
| Random-looking ROIs | `vec_to_matrix` round-trip; stability; `kept_rois` |
| PyG collation errors | Non-tensor `Data` attributes |

---

## 16. Dependencies & external services

| Dependency | Risk |
|---|---|
| ABIDE S3 bucket (`fcp-indi`) | Layout change breaks acquisition; mitigated by local cache |
| nilearn `fetch_abide_pcp` | Argument names change across versions — pin |
| PyTorch Geometric | Coupled to torch/CUDA |
| nilearn atlas fetchers (AAL, HO, Dosenbach, Yeo) | Downloaded on first use |
| GitHub Actions | Free tier |
| NITRC account | Only for ABIDE II (not used) |
| W&B, Colab | Planned; not used in practice |

Costs: zero.

## 17. Security & privacy

ABIDE is de-identified and publicly released; secondary analysis needs no ethics clearance.
**Redistribution prohibited** — `data/` gitignored. Low re-identification risk (ROI time series, no
structural images). No secrets in code or configs **[Verified]**. Run JSONs contain public ABIDE
SUB_IDs and predictions only. Citations required: Di Martino et al. (2014), Craddock et al. (2013),
the ABIDE funding acknowledgement, atlas papers. The "what we do not claim" statement exists to
prevent misuse as a diagnostic.

---

## 18. Future work / recommendations

| Priority | Item | Why |
|---|---|---|
| P0 | Settle the cohort (70 vs 100) and state it once (§23 C1) | Every number depends on it |
| P0 | Edge-density ablation (5/10/20/50%, kNN) | The pilot's explicit, falsifiable prediction |
| P0 | Fair edge-free control (B5); standardise population features (B6) | Current controls are not trustworthy |
| P1 | Fix ROI labelling (B7); move RQ5 to AAL/HO or compute CC200 centroids; run the implemented Yeo-7 enrichment test | Unblocks interpretability |
| P1 | End-to-end hybrid + adversarial λ sweep | Implemented, never run; the RQ4 lever ComBat failed at |
| P1 | BrainNetCNN early stopping; ≥ 3–5 seeds everywhere; `run_cv` reads cached splits; cohort in the run identity | Fair comparisons |
| P1 | Published-baseline table with a protocol column | The paper's central argument (S6) |
| P2 | ABIDE I → II; ADHD-200 transfer (same INDI infrastructure); multimodal sMRI | Generalisation |
| P3 | Dynamic FC | Descoped; next project |

**What to do differently** — recorded at design time and confirmed by experience: write leakage
tests before results; build the sex/site control tasks in week one; save per-fold probabilities
from the first run **[Design: S2]**. Added in hindsight: run the **whole** configuration grid before
trusting any table (six bugs hid behind green tests); keep design docs and the bug log in the repo;
make script defaults match the decisions actually taken; commit work before handing over.

---

## 19. Material for the final report

**Key achievements (Amartya's part)**
1. Research framing that cannot fail uninformatively (protocol as the research question).
2. A ~2,900-line tested package that makes fold-safety structural: Pipelines, spying leakage tests, label-shuffle control, CI gate.
3. Three graph formulations, nine model families, native ComBat with explicit LOSO policies, staged hybrid with GRL, stability-aware explainability, paired statistics with Holm correction.
4. ABIDE I curated (871 subjects, four atlases) and a 64-run pilot (36 CC200 + 28 atlas).
5. Empirical leakage evidence: full-pipeline label shuffle at chance (0.525 / 0.505).

**Challenges overcome**

| Challenge | Resolution |
|---|---|
| Topic saturation | Reframed around the evaluation-protocol gap (S1) |
| Leakage risk (tangent, selection, ComBat, triangle convention) | Pipelines, fit-size assertions, spying tests, own vectorisation |
| Site heterogeneity | Made it RQ4 and a modelling objective (GRL); ComBat unseen-site problem turned into declared policies |
| Small N vs high dimension | In-fold selection, heavy regularisation, declared MDD |
| Vocabulary barrier | Primer + glossary (S6) |
| Six silent bugs incl. a corrupted headline number | Found by running the full grid; root cause model-name-as-key |
| Data acquisition pitfalls (`func_preproc`, Kaggle copies) | Explicit derivatives, provenance rule |

**Quantitative results** — §14.3–14.4 (pilot, exploratory). Headline: best 0.674 k-fold / 0.643
LOSO; no GNN beat any full-matrix model; ComBat passthrough exactly 0.500 under LOSO; k-fold→LOSO
drops small (≤ 0.05), far smaller than the literature's collapse.

**Lessons learned**
1. How a result is measured matters more than which model produced it.
2. Rigour is a contribution; a defensible lower number beats an impressive leaky one.
3. Negative results are designable.
4. Name confounds before modelling.
5. Infrastructure is not overhead.
6. A green unit-test suite does not prove the pipeline — run the whole grid.
7. An experiment's identity is its full configuration **and cohort**, never its model name.
8. Script defaults must match decisions, or the next person silently gets a different cohort.

---

## 20. Open questions

1. **Final cohort: 871 (70) or 846 (100)?** (§23 C1.)
2. Why were Hydra and W&B dropped?
3. Why were the Scope/Spec/presentation pack removed from git (`8e18375`)?
4. Was the 3–4 Sep progress deck presented? Why did the mid-sem use a new deck on 846?
5. S3/S4 dated 5 Sep vs data already downloaded on 4 Sep — which came first?
6. Contents of the never-read `ClaudeCode-Prompts.md`, `Dataset-Guide.md`, `Link-Directory.md`, the .docx and the .pptx (deleted 30 Nov).
7. Was the 30 Nov deletion intentional?
8. Who wrote the "Method Walkthrough" PDF (23 Sep)?
9. Feedback from the 12 Oct evaluation? Did the panel request changes?
10. Should the uncommitted 5 Sep work (phenotype severity/QA, per-atlas splits, `func_preproc` assertion) be restored from the transcript and committed?
11. Paper venue and draft status; public repo status; final deadline.

---

## 21. Glossary

### 21.1 Brain imaging
| Term | Meaning |
|---|---|
| fMRI / BOLD | Indirect measure of brain activity via blood oxygenation |
| Resting-state fMRI | Scan while lying still, doing nothing |
| EEG | Different technology (scalp electrodes) — **not used** |
| Timepoint / TR | One whole-brain snapshot / time between snapshots (~2 s) |
| ROI, atlas, parcellation | Brain region; the map dividing the brain (CC200 = 200 functional regions, AAL = 116 anatomical, HO ≈ 110, CC400 = 392) |
| MNI coordinates | Standard brain coordinate system |
| Framewise displacement | Head motion between snapshots; higher in our ASD group |
| ALFF / ReHo | Regional activity measures (not used) |

### 21.2 Connectivity
| Term | Meaning |
|---|---|
| Functional connectivity / connectome | Co-fluctuation of two regions / the full matrix |
| Pearson / partial correlation | Co-movement / direct-only co-movement |
| Tangent space embedding | Connectivity relative to a group mean — **stateful, fit on train only** |
| Fisher z-transform | arctanh(r), makes correlations statistics-friendly |
| DMN, salience network, Yeo-7 | Networks implicated in ASD / standard 7-network grouping |

### 21.3 Machine learning
| Term | Meaning |
|---|---|
| GNN; GCN/GAT/GIN/SAGE/ChebNet | Graph neural network and variants (GAT uses attention) |
| Node / edge / node feature | Region / connection / data per region (here: its connectivity profile) |
| Pooling / readout | Collapse a graph to one vector |
| Transductive | Test features visible, labels hidden |
| Embedding | Compact per-subject vector |
| GRL / adversarial training | Gradient reversal to hide site information |
| Over-smoothing | Too many layers → identical nodes |
| BrainNetCNN | CNN with edge-to-edge filters on the connectivity matrix |

### 21.4 Evaluation
| Term | Meaning |
|---|---|
| k-fold / LOSO | Random folds / hold out one hospital at a time |
| Data leakage | Test information influencing training |
| Balanced accuracy | Mean of sensitivity and specificity |
| AUC-ROC | Ranking quality, 0.5 = chance |
| DeLong / Nadeau–Bengio / Holm | Paired AUC test / corrected CV t-test / multiple-comparison correction |
| Permutation test | Chance level by shuffling labels |
| ComBat | Removes scanner effects while preserving covariates |
| MDD | Minimum detectable difference (~3 pts here) |

### 21.5 Clinical
ADOS (observation-based severity), ADI-R (caregiver interview), SRS (social responsiveness),
FIQ/VIQ/PIQ (IQ), phenotype (non-imaging data), TC (typical control).

### 21.6 Project conventions
| Term | Meaning |
|---|---|
| `y` | 1 = ASD, 0 = TC; set once in `phenotype.py` |
| `SITE_ID` | LOSO grouping variable — load-bearing |
| `-9999` | ABIDE missing value → NaN |
| Leakage suite | `tests/test_no_leakage.py` |
| Protected core | Phase 1, leakage tests, LOSO |
| `CONFIG_KEYS` | `[model, conn_kind, atlas, harmonize, unseen_site]` |
| Default config | No harmonisation + Pearson; the only runs paired in model-vs-model stats |
| `passthrough` / `transductive` / `reference` | ComBat policies for an unseen site |
| Edge-free control (`mlp_graph`) | Node features, no edges |
| Pilot grid | 36 CC200 runs (4 Sep) + 28 atlas runs (5 Sep), 871, 1 seed |
| Underpowered fold | LOSO site with n < 20 |

---

## 22. Chat history digest

### 22.1 claude.ai scoping sessions **[Design]**

| Session | Date | Worked on | Key decisions | Outcome |
|---|---|---|---|---|
| S0 Topic selection | ~Aug | Three candidates | D0 | ASD-GNN chosen |
| S1 Scope | 31 Aug | End-to-end scope | D1, D2, D5, D7, D8, D10–D12 | 15-section scope document |
| S2 Engineering spec | 31 Aug | Contracts, signatures, milestones | D6, D9, D13, D14, leakage-suite design, 14 milestones | Coding Spec |
| S3 Dataset spec | 5 Sep | Acquisition, phenotype reference, QC | D3, D4, D15, D16; Kaggle rejected | Dataset Guide + Link Directory |
| S4 Claude Code prompts | 5 Sep | Data-acquisition prompts | Browser automation rejected; `CLAUDE.md` conventions block | Prompt file |
| S5 Document production | 7 Sep | Word + deck | — | 17 pages, 20 slides |
| S6 Council review | 7 Sep | Six-perspective critique | D17–D21 | 8 fixes → 23 pages, 24 slides |

**Council review (S6) — verdict:** scope sound; one systematic failure (accessibility: 40+
unexplained terms, no glossary) and seven gaps (30-second explanation, hybrid diagram, "what we do
not claim", statistical power/MDD, scan-length threshold, protocol-column baseline table, demo/env
pinning/mentor checkpoints). Two lines worth quoting: *"The impact depends entirely on the leakage
audit being real"* and *"This design produces a result either way, because the research question is
about the evaluation protocol rather than the model."*

### 22.2 Claude Code build sessions (~31 Aug → ~10 Sep) — transcripts lost
Reconstructed from git, mtimes and `presentation/*.md`: codebase built milestone by milestone on
synthetic data → 3–4 Sep overnight: environment repair, ABIDE download, 871 cohort (min 70),
36-run grid, six bug fixes, presentation pack → 5 Sep: first commit, docs removed from git, atlas
pilot, uncommitted per-atlas/phenotype changes, `CLAUDE.md` → 6–10 Sep: CI/configs/tests/Info.

### 22.3 Claude Code session `aae8e1f5` (this Mac), 20 → 30 Nov

**20 Nov — exploration and documentation.** Read repo, Scope, Council Review, `CLAUDE.md`, all
72 run JSONs (64 pilot + 8 M8); identified the two cohort states (871/20/1 seed vs 846/19/5 seeds;
M8 results had been copied in on 20 Nov). Recorded the uncommitted 5 Sep diff: `phenotype.py`
(severity `ados_total/comm/social/severity`, `srs_total`, VIQ/PIQ, `perc_fd`/`num_fd`, DSM-IV, QA
metrics, rater flags, `in_dimartino`, handedness; `qa_group_differences()` Welch t + Cohen's d;
`severity_coverage`), `download.py` (`func_preproc` assertion), `01_build_features.py` (per-atlas
QC/splits), `.gitignore`. AAL/HO/CC400 phenotype CSVs on disk still carry those columns, proving
the code ran. Diagnosed B5/B6 and the ComBat passthrough collapse. Wrote `asd-gnn/context.md`
(incl. the mentor-form contribution table) and `asd-gnn/GNN-plan.md` — both since deleted from disk.

**27 Nov — "audit and complete the project" (interrupted).** Found the iCloud-dataless venv;
built `~/.venvs/asdgnn`; 85/85 tests. Rebuilt the CC200 cache at `--min-timepoints 100` (846/391/455/19,
same 21 ROIs, drift 0.0915) and verified the folds are **identical** to the M8 runs (50/50, 19/19).
Made code fixes (cached splits, fair edge-free control, population scaler, `val_score`, GNN label-
shuffle + overfit sanity, `08_select_config.py`; 87 tests) — **all discarded** when the tree was
reset to `8f9740e`, so none are counted as implemented. Side effect still present: **the local
CC200 cache now holds 846 subjects.**

**30 Nov.** Searched `~/.claude` for other sessions (none); re-ran tests/lint/smoke on `8e18375`;
confirmed `src/`, `tests/`, `configs/`, CI and scripts `00`–`06` are unchanged since; wrote
`CONTEXT-AMARTYA.md`; received `claudechat.md`; merged both into this file.

---

## 23. Design vs implementation — every contradiction

| # | Design record says | Code / runs say | Verdict |
|---|---|---|---|
| **C1** | **Min scan length 100**, 150 as sensitivity — "keeps the headline comparable to the 871 convention" (S6, 7 Sep) | Pilot used **70** (4 Sep), `CLAUDE.md` (5 Sep) insists on 70 "not the default 100"; script default is 100; M8 used 100 → 846 | The 7 Sep decision is later than the pilot, but its stated reason is wrong (100 removes OHSU → 846). **Team must choose one** and report the other as sensitivity |
| C2 | Prefer neuroHarmonize | Native `ComBatTransformer` | Implementation better (unseen-site policies) |
| C3 | Hydra configs; "an experiment is a config" | argparse; YAMLs unread | Not implemented |
| C4 | W&B from week 1; `WANDB_API_KEY` | Not used | Not implemented |
| C5 | Splits generated once, cached, read by every model | Cached but regenerated in `run_cv` | Equivalent today; fix wiring |
| C6 | ≥ 3 seeds, preferably 5 | Pilot 1 seed (CLI default) | Pilot exploratory only |
| C7 | 17 sites | 20 SITE_ID labels (19 after QC at 100) | Code correct; say "17 acquisition sites, 20 labels" |
| C8 | 19,900 features (CC200) | 15,931 (179 ROIs after QC) | Code correct |
| C9 | Three atlases | Four fetched and run (+CC400) | Superset |
| C10 | Sex control AUC ≥ ~0.80 | 0.579 / 0.588 balanced accuracy | Expectation not met; worth a sentence |
| C11 | Site-prediction control | Binary PITT-vs-rest | Describe precisely |
| C12 | Per-sex metrics; motion-stratified sensitivity | Not implemented (motion correctly not used to exclude) | Gap |
| C13 | Nested CV for hyperparameters | Fixed defaults | Gap |
| C14 | TopK/SAG pooling options | mean/max/sum/mean+max only | Gap |
| C15 | Download ~1.5–2.6 GB; working ~10 GB | ~350 MB per atlas; caches 61–211 MB | Overestimate |
| C16 | Hybrid embedding 64-d via bottleneck | Script uses pooled encoder output (hidden=64); `--emb-dim` unused | Functionally 64-d |
| C17 | Expected k-fold 68–76% | Pilot best 0.674 bal. acc. | Slightly under band |
| C18 | Dataset/prompt sessions 5 Sep | Data downloaded 3–4 Sep by code | Order unclear (§20 Q5) |
| C19 | ComBat expected to help LOSO (H3) | Hurt LOSO under every policy | Refuted — report it |
| C20 | GNNs beat SVM by 3–8 pts under k-fold (H1) | Every GNN below SVM | Refuted — report it |

---

## Coverage check

**Covered:** every top-level module of `src/asdgnn/` (data, harmonize, models, train, stats,
explain, viz, utils), all scripts `00`–`06`, notebook builder, configs, tests, CI, Makefile;
sessions S0–S6, the lost build sessions (reconstructed), and session `aae8e1f5`; all decisions
D0–D34.

**Not covered, and why:** contents of the five never-read `Info/` documents (deleted before being
opened); the reasons behind Hydra/W&B/doc-removal choices (no record); Bhavya's Part 2 (out of
scope — append it); raw September Claude Code transcripts (deleted by retention).
