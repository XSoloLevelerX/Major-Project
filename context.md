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


---
---

# PART 2 — Bhavya's work: M8 baselines, mid-sem materials, M9–M14 runs, and the current state

**Written:** 30 November 2026, on Bhavya's Mac, by Claude Code session `beaece8e-29ee-4063-b422-3de8a8011d11`
(Claude Opus 5.5), appended to Amartya's Part 1 as Part 1 requests.
**Covers:** everything after Amartya's commit `8e18375`: commits `a2847fa`, `b6c6b1c` (11 Oct),
`9c924d8` (20 Nov), `8f9740e` (26 Nov), the `Evaluation Files/` pack, the Method Walkthrough PDF,
and the state of the repository at `50a0b3e` as re-checked on 30 Nov.
**Part 1 is not edited.** Where Part 2 corrects or extends Part 1, it says so explicitly (§P2-23).

### Labels used in Part 2

| Label | Meaning |
|---|---|
| **[Verified]** | Read in code/git/run JSONs, or run on 30 Nov 2026 on Bhavya's Mac and the output seen |
| **[From chat: S-B2 date]** | Discussed in Claude Code session `beaece8e` (S-B2, 20–30 Nov) |
| **[Inferred]** | Best reconstruction; reason given |
| **Unknown — ask the developer** | Not established; collected in §P2-20 |

---

## P2-0. Source inventory for Part 2

### P2-0.1 Chat sessions

| ID | Tool / model | Dates | Available? | Notes |
|---|---|---|---|---|
| S-B1 | Claude Code, **Claude Opus 5.5** (from `Co-Authored-By` on `a2847fa`, `b6c6b1c`) | ~8–11 Oct 2026 | **No.** Not in `~/.claude/projects/` on Bhavya's Mac. Most likely removed by Claude Code's ~30-day transcript retention (`cleanupPeriodDays`) **[Inferred]** | Produced M8 runs, the 07 figure script, the baselines notebook, the literature chart, the `Evaluation Files` pack. Reconstructed below only from git, run JSONs and file timestamps |
| S-B2 | Claude Code, Claude Opus 5.5, `beaece8e-…` | 20 → 30 Nov 2026 | **Yes** (this session) | Push access, README, mentor form, M9–M14 runs, this document |
| Other | — | — | Searched all 8 folders under `~/.claude/projects/` for ABIDE / asd-gnn / autism / "Major Project". 3 hits, all unrelated (SSH, DB, Unipile) **[Verified]** | — |

There is no `CLAUDE.md`, notes folder or chat export on Bhavya's machine; the project memory folder is empty **[Verified]**.

### P2-0.2 Files outside the repository (Bhavya's Mac, `~/Data/College Work/Major Project/`)

| File | What it is | Verified facts |
|---|---|---|
| `Major Project — Method Walkthrough.pdf` | 6-page plain-language explainer for the panel | Title page dated **23 Sep 2026**; PDF creation metadata **8 Oct 2026**; no author metadata. Content summarised in §P2-7.3. **Author Unknown — ask** |
| `Evaluation Files/` + `Evaluation Files.zip` (11 Oct 19:38, 28 files, 3.9 MB) | Hand-off pack for the 12 Oct mid-sem evaluation | **Byte-identical** to the committed M8 outputs: all 6 tables/QC files = `a2847fa`; notebook = `a2847fa`; all 6 slide figures = `b6c6b1c` **[Verified with cmp]**. It contains **no** M9–M14 results |
| `Student Performa … END term Eval (1).pdf` | End-term form (WhatsApp download) | Section A drafted in S-B2 (§P2-19.4) |

---

## P2-1. Executive summary (whole project, as of 30 Nov 2026)

The project asks how much of the reported GNN advantage on ASD-vs-control classification from
resting-state fMRI (ABIDE I) survives leakage-free, leave-one-site-out evaluation. **Amartya** built
the full leakage-audited `asd-gnn` package and ran an exploratory 1-seed pilot (Part 1). **Bhavya**
ran the report-grade runs on the **846-subject** cohort with 5×10-fold and 19-site LOSO on shared
splits: classical baselines (M8, 9–11 Oct) and brain-graph GCN/GAT, edge-free control, population GCN,
ComBat, the stage-wise hybrid and attention explainability (M9–M14, 26 Nov).

**Headline result [Verified]:** logistic regression on the flat connectivity vector is best
(**64.7% k-fold / 64.5% LOSO balanced accuracy**); GCN 58.9 / 59.7, GAT 58.8 / 56.8, hybrid
59.4 (5-fold) / 59.1, population GCN ≈ chance, ComBat does not help under LOSO. **No graph model beats
the linear baseline** — the same conclusion as the September pilot. The k-fold→LOSO drop is small
for every default-config model (≤ 2 points), much smaller than the literature's collapse.

**Not done / not trustworthy yet:** the M12 full zoo; a fair edge-free control (B5); scaled
population features (B6); correct ROI names (B7); CI has **never run** on GitHub (§P2-11).
Several claims written into the README on 26 Nov overstate the evidence (§P2-23.2).

---

## P2-2. Goals & scope — what Part 2 set out to do and what it cut

| Goal | Origin | Outcome |
|---|---|---|
| M8: classical baselines on real data under both protocols, 5 seeds | Milestone plan (Part 1 §2.7) | ✅ Done 9 Oct (runs), committed 11 Oct |
| Mid-sem evaluation material (12 Oct) | Course requirement | ✅ Figures, demo notebook, literature chart, `Evaluation Files` pack |
| Document M8 in the README | User request, S-B2 20 Nov | ✅ `9c924d8` |
| Fill the end-term mentor form, Section A | User request, S-B2 20 & 26 Nov | ✅ drafted (§P2-19.4) |
| "Complete the project" (M9–M14) | User request, S-B2 26 Nov: *"so everything is completed right? If not then complete the project"* | ✅ core models run; ⚠️ several known defects unfixed (code was **not** changed) |

**Explicitly cut in S-B2 [From chat: S-B2 26 Nov]:**
- **M12 full zoo (~1,000 runs: GIN/SAGE/Cheb/BrainNetCNN × tangent × both protocols)** — estimated at
  days on a laptop; replaced by the core subset GCN, GAT, edge-free, population GCN, ComBat, hybrid,
  explainability. Recorded as "not run" in the README.
- **Hyperparameter tuning / nested CV** — not attempted; all GNNs use CLI defaults except population GCN.
- **Code fixes** — none made. The session only ran existing code, so every defect listed in Part 1
  §11 (B1–B13) is still present in the runs reported here.

---

## P2-3. Status at a glance (current, at `50a0b3e`)

| Item | Status | One-line note |
|---|---|---|
| M1–M7 (skeleton → leakage suite) | ✅ Done | 85/85 tests, 14/14 leakage tests pass on 30 Nov **[Verified]** |
| M8 classical baselines (SVM, logreg, ridge, RF) | ✅ Done | 846 cohort, 50-fold k-fold + 19-fold LOSO, run 9 Oct |
| Presentation figures (`scripts/07_baseline_figures.py`) | ⚠️ **Broken if re-run** | Keys runs by model name → now picks ComBat runs (P2-B1). Committed PNGs are still correct |
| Baselines demo notebook | ⚠️ Same bug + 7 ruff errors | Outputs committed 11 Oct are correct |
| Literature dot-plot | ⚠️ Not reproducible | No script in the repo generates it (made in lost S-B1) |
| M9 brain graphs | ✅ Done | Mean degree 17.8 (top-10%) |
| M10 GCN, GAT | ✅ Run | 50-fold + LOSO; CLI-default hyperparameters (YAMLs ignored, B1) |
| Edge-free control (`mlp_graph`) | ⚠️ Run but unfair | Mean-pools node features (B5) → ≈ chance |
| M11 population GCN | ⚠️ Run, near chance | Unscaled node features suspected (B6) |
| M12 full zoo | ❌ Not run | Descoped |
| M13 ComBat | ✅ Run | k-fold 0.652; LOSO passthrough 0.500 (collapse), reference 0.579 |
| M13 hybrid (stage-wise) | ✅ Run | k-fold only 5 folds (script default); end-to-end/adversarial **not run** |
| M14 explainability (GAT attention) | ⚠️ Run | Stable (Spearman 0.959) but ROI names are post-QC indices (B7) |
| M14 tables / stats / figures | ✅ Regenerated 26 Nov | Holm-adjusted results in `stats_*.json` — see §P2-14.4 |
| `notebooks/results.ipynb` | ❌ Stale | Still shows Amartya's 36 pilot runs from 5 Sep (P2-B4) |
| CI (GitHub Actions) | ❌ **Never ran** | Workflow sits in `asd-gnn/.github/`, not the repo root; 0 runs on GitHub (P2-B2) |
| README | ⚠️ Partly overstated | §P2-23.2 lists corrections |
| ABIDE II, W&B, Hydra, demo app | ❌ Not started | As in Part 1 |

---

## P2-4. Tech stack actually used for Part 2 runs

| Component | Version on Bhavya's Mac **[Verified, `.venv` installed 9 Oct 00:49]** | Note |
|---|---|---|
| Python | 3.11.15 (uv-managed, `.venv/pyvenv.cfg`, uv 0.12.3) | Homebrew `python3` is 3.14 and `python` is a zsh alias to it; scripts must be run as `.venv/bin/python` |
| torch | **2.14.1** | README table says 2.13.0 (Amartya's environment) — drift |
| torch-geometric | 2.8.0.post1 | matches |
| scikit-learn | **1.9.1** | README says 1.8.0 |
| nilearn | **0.14.1** | README says 0.14.0 |
| numpy / scipy / pandas / matplotlib | 2.4.6 / 1.17.1 / 3.0.6 / 3.11.2 | |
| tabulate | added to `pyproject.toml` in `a2847fa` because `03_aggregate_results.py` needs it **[Verified]** | |
| jupyter / nbconvert | used by `make baseline-report` | |
| ruff | in venv | 7 errors (P2-B3) |
| Hardware | Apple Silicon Mac, 10 cores, 16 GB RAM **[Verified: sysctl]** | GNNs ran with `device=auto` → **MPS (Apple GPU)** **[Verified: run configs]**. Amartya measured CPU faster than MPS for these graphs (Part 1 §4), so Part 2 GNN runtimes are probably pessimistic **[Inferred]** |

No new libraries were chosen in Part 2; all choices are Amartya's (Part 1 §4).

---

## P2-5. Architecture — what Part 2 added

```mermaid
flowchart LR
    subgraph Existing["Amartya's pipeline (unchanged)"]
      F[01_build_features<br/>846 cohort, splits.json] --> E[02_run_experiment<br/>run_cv per fold]
      E --> R[(results/runs/*.json)]
      R --> A[03_aggregate → tables + stats]
      R --> FG[04_make_figures]
      H[06_hybrid] --> R
      X[05_explain] --> RI[(results/explain/roi_importance.json)]
    end
    subgraph Added["Bhavya, a2847fa (11 Oct)"]
      R --> P7[07_baseline_figures.py<br/>→ results/figures/presentation/*.png]
      R --> NB[build_baseline_notebook.py<br/>→ baselines.ipynb]
      LIT[literature_dotplot.png<br/>no generator in repo]
    end
    P7 --> EV[Evaluation Files/ (outside repo)]
    NB --> EV
    A --> EV
    style P7 fill:#ffe6e6
    style NB fill:#ffe6e6
```

Red = keys runs by `(model, protocol)` only (P2-B1).

**Make targets added in `a2847fa` [Verified]:** `logreg` added to `baselines`; new
`baseline-report: tables` → `07_baseline_figures.py` → `build_baseline_notebook.py` →
`jupyter nbconvert --execute --inplace notebooks/baselines.ipynb`.

---

## P2-6. Codebase walkthrough — files added or changed after `8e18375`

| Path | Commit | What it does |
|---|---|---|
| `Makefile` | `a2847fa` | Adds logreg to `baselines`, adds `baseline-report`. **Does not pass `--n-seeds 5`** although the committed M8 runs used 5 seeds (P2-B5) |
| `pyproject.toml` | `a2847fa` | + `tabulate` |
| `data/processed/splits.json` | `a2847fa` | Regenerated for the 846 cohort (was 871). The only tracked file in `data/` |
| `scripts/07_baseline_figures.py` (145 lines) | `a2847fa` | Writes 5 PNGs to `results/figures/presentation/`: `bal_acc_bars.png` (logreg/SVM/RF/ridge, k-fold vs LOSO, chance line), `roc_kfold.png`/`roc_loso.png` (pooled ROC with AUC in legend), `per_site_logreg.png` (LOSO per-site bars, mean line), `connectivity.png` (one subject's 179×179 Fisher-z matrix + ASD−TC group-mean difference). Custom palette and fonts. Builds `runs[(model, protocol)]` (P2-B1) |
| `notebooks/build_baseline_notebook.py` (270 lines) → `baselines.ipynb` | `a2847fa` | 6-section demo: (1) cohort after QC with per-site table; (2) one brain as features (15,931 upper-triangle values; largest group difference 0.096 Fisher-z); (3) **live** 5-fold SVM + logreg in ~10 s plus a label-shuffle check with a pass band of 0.40–0.60; (4) full saved results; (5) per-site LOSO; (6) significance. Reads *all* run JSONs and picks logreg with `next(...)` (P2-B1) |
| `results/figures/presentation/*.png` | `a2847fa`, `b6c6b1c` | Slide figures; `literature_dotplot.png` replaced in `b6c6b1c` ("drop Nielsen 2013 after review refresh") |
| `results/runs/*.json` (8 → 22 files) | `a2847fa`, `8f9740e` | Force-added although `results/` is gitignored, so the evidence is visible on GitHub (commit message) |
| `results/tables/*`, `results/qc/*`, `results/explain/roi_importance.json`, `results/figures/*.png` | both | Regenerated by `03`/`04`/`05` |
| `asd-gnn/README.md` | `9c924d8`, `8f9740e` | "Current results" sections for M8 and M9–M14, milestone statuses, known-issue note |
| `context.md` (repo root) | `50a0b3e` (Amartya) | Part 1 of this document |

Unchanged since `8e18375` **[Verified: git diff --stat]**: everything in `src/`, `tests/`, `configs/`,
`.github/`, scripts `00`–`06`, `build_results_notebook.py`, `results.ipynb`.

---

## P2-7. Data — what Part 2 used

### P2-7.1 Cohort [Verified: `results/qc/*.json`, run JSONs]

| Property | Value |
|---|---|
| Build | `01_build_features.py --atlas cc200`, default `--min-timepoints 100`, on **9 Oct 01:37** (cache/split mtimes) |
| Subjects | **846** (391 ASD / 455 TC) from 871; all 25 dropped are OHSU, `too_few_timepoints(78<100)` |
| Sites | 19 (LOSO folds), largest NYU 172, smallest CMU 11; CALTECH (15) and CMU (11) under the n<20 "underpowered" flag |
| ROIs / features | 179 of 200 / 15,931 |
| k-fold | StratifiedKFold on y, 10 folds × 5 seeds = 50 folds; max site-proportion drift across folds 0.0915 |
| Raw data size on disk | `data/` 433 MB (CC200 only on this Mac) |

This is Part 1's "846 build" — so **every Part 2 number is on 846, not the pilot's 871** (Part 1 §23 C1).
All Part 2 runs share one split structure: `run_cv` regenerates splits deterministically rather than
reading `splits.json` (Part 1 B3), and Amartya verified on 27 Nov that the regenerated folds are
identical to the M8 runs (Part 1 §22.3). The DeLong tests confirm 846 paired subjects in every
comparison **[Verified]**.

### P2-7.2 Per-site sample sizes (LOSO folds)

NYU 172 · UM_1 86 · USM 67 · UCLA_1 64 · PITT 50 · MAX_MUN 46 · TRINITY 44 · YALE 41 · UM_2 34 ·
KKI 33 · LEUVEN_1 28 · LEUVEN_2 28 · OLIN 28 · SDSU 27 · SBL 26 · STANFORD 25 · UCLA_2 21 ·
CALTECH 15 · CMU 11 **[Verified: baselines.ipynb output]**.

### P2-7.3 The Method Walkthrough PDF vs the code

The 6-page PDF (dated 23 Sep, created 8 Oct; author unknown) is written for a lay panel. Where it
differs from what was built, the code is right:

| PDF says | Actually |
|---|---|
| "CC200 gives 200 regions", "200×200 matrix", "all 200 regions" | 179 regions after QC (21 constant parcels dropped) |
| "Subjects ~870" | 846 in all report-grade runs |
| Models: GCN, **GraphSAGE**, GAT | GraphSAGE ran only in Amartya's 1-seed pilot, not on 846 |
| "ComBat … removes site differences **before training**" | ComBat is fitted inside each fold on training sites only; under LOSO the held-out site needs a declared policy |
| Interpretability: "check whether [regions] match … the default mode network" | Not possible on CC200: nilearn has no names/coordinates (Part 1 §7.3), and ROI labels are additionally shifted (B7) |
| "17+ scanners" | 17 acquisition sites, 20 SITE_ID labels, 19 after QC |

---

## P2-8. Decision log — Part 2

| # | Decision | Alternatives | Reasoning | Trade-off | Source | Still right? |
|---|---|---|---|---|---|---|
| BD1 | Run M8 on the **846** cohort (default `--min-timepoints 100`) | 871 (`--min-timepoints 70`, as in the pilot) | **Unknown — ask Bhavya.** [Inferred] the script default was used; it matches the council-review decision D17 | Loses all of OHSU (one LOSO fold) and breaks comparability with the pilot | S-B1 (lost) | ⚠️ Defensible, but must be stated once in the report (Part 1 C1) |
| BD2 | Make **logistic regression** a headline baseline next to SVM | SVM alone (original Makefile) | [Inferred] standard in the ABIDE literature (Abraham 2017) and interpretable | — | `a2847fa` Makefile comment | ✅ It is the best model |
| BD3 | 10-fold × **5 seeds** for k-fold | 1 seed (CLI default) | Matches the design (≥3 seeds) and `configs/protocol/kfold.yaml` | 5× runtime (logreg k-fold 2.7 h) | run configs | ✅ — but the Makefile was not updated (P2-B5) |
| BD4 | Force-add `results/` to git despite `.gitignore` | Keep results local | "so the evaluation evidence is visible on GitHub" | ~100k-line JSON diffs | `a2847fa` message | ✅ Mentors check the repo |
| BD5 | Separate presentation-figure script + generated demo notebook | Hand-made slides | Follows D30 (no logic in notebooks); live demo for the panel | Duplicates `04_make_figures` | `a2847fa` | ✅ idea; ❌ model-name keying (P2-B1) |
| BD6 | Literature chart: Heinsfeld 2018, Parisot 2018, Abraham 2017; **Nielsen 2013 removed** | Keep Nielsen | "after review refresh" — exact reason **Unknown — ask** | Mixes accuracy (literature) with balanced accuracy (ours); label on the axis says so | `b6c6b1c` | ⚠️ Make it reproducible; state the metric mismatch |
| BD7 | Push access by inviting **Shadow0506** as a collaborator on `XSoloLevelerX/Major-Project` | Push from a fork; log in as XSoloLevelerX | The Mac's GitHub credential is Shadow0506's; repo owned by XSoloLevelerX | — | S-B2 20 Nov | ✅ |
| BD8 | Mark M1–M7 "done" in the README | Leave blank | 85/85 tests green, which is each milestone's closing condition | M1 says "CI" — CI has never run (P2-B2) | S-B2 26 Nov | ⚠️ M1 overstated |
| BD9 | Run the M9–M14 **core subset**, skip M12 | Full grid | Full grid = days on a laptop; user asked to complete before submission | No GIN/SAGE/Cheb/BrainNetCNN/tangent on 846 | S-B2 26 Nov | ✅ given time |
| BD10 | Restart GNN k-fold runs with `--n-seeds 5` after the first GCN run used 1 seed (10 folds, 0.607) | Keep 10-fold GNN runs | Paired tests need identical fold structure to the 50-fold baselines | +~1.5 h | S-B2 26 Nov | ✅ |
| BD11 | Population GCN with the YAML values passed by hand (`--lr 0.005 --patience 50 --epochs 300`) as the official run | CLI defaults (lr 1e-3, patience 20) — first run 0.522, many folds predicting one class | The YAML is the repo's intended configuration; `02_run_experiment.py` ignores it (B1) | Only pop_gcn got this treatment; GCN/GAT use CLI defaults | S-B2 26 Nov | ⚠️ Inconsistent across models |
| BD12 | Add a population-GCN LOSO run **without the site term** (`--pheno-terms sex,age`) | Only the default graph | Test the README's "disconnected held-out site" hypothesis | Two pop_gcn LOSO rows look identical in the tables (P2-B9) | S-B2 26 Nov | ✅ (result: 0.541 vs 0.516, but 0 isolated nodes either way → disconnection is **not** the cause) |
| BD13 | ComBat LOSO: keep the `passthrough` run (0.500) as a documented failure and add `--unseen-site reference` | `transductive` (uses the unlabeled held-out site) | `reference` uses training data only, so no test information; passthrough collapse is informative | Transductive not run on 846 (pilot: 0.588) | S-B2 26 Nov | ✅ |
| BD14 | Hybrid and explainability with script defaults (5 folds, 1 seed) | Pass `--n-splits 10` + seeds | Time | Hybrid k-fold not pairable by t-test (stats skip it, correctly) | S-B2 26 Nov | ⚠️ |
| BD15 | Report weak/negative results instead of tuning further | Tune GNNs until they beat logreg | Time; tuning on the test protocol without nested CV would be leakage of its own kind | Lower numbers | S-B2 26 Nov | ✅ |
| BD16 | GNNs ran on `device=auto` (MPS) | CPU | Not a deliberate choice — default | Slower than CPU per Amartya's measurement | run configs | ⚠️ |
| BD17 | Append Part 2 to Amartya's `context.md` rather than write a new file | Overwrite / separate file | Part 1 explicitly asks for it; keeps one document | Long file | S-B2 30 Nov | ✅ |
| BD18 | Mentor form: SDG 3; AI tools declared as Claude/Claude Code | — | Diagnosis support = health | — | S-B2 20/26 Nov | ✅ (but see §P2-19.4 caveats) |

---

## P2-9. Timeline — Part 2 (all times IST)

| Date | Event | Source |
|---|---|---|
| 23 Sep (dated) / 8 Oct (file created) | Method Walkthrough PDF | PDF metadata |
| **9 Oct 00:47–00:50** | Repo cloned to Bhavya's Mac; uv venv created (torch 2.14.1, sklearn 1.9.1) | file mtimes |
| 9 Oct ~00:50–01:37 | ABIDE CC200 downloaded; 846 cohort and `splits.json` built | `data/` mtimes |
| **9 Oct 01:39 → 09:24** | M8 runs: SVM k-fold 64 s, SVM LOSO 34 min, logreg k-fold **2.7 h**, logreg LOSO 20 min, ridge k-fold 87 min, ridge LOSO 10 min, RF k-fold 14 min, RF LOSO 28 s. All tagged git `8e18375` | run JSON timestamps |
| 11 Oct 15:57 | `a2847fa` M8 commit (figures script, demo notebook, results force-added) | git |
| 11 Oct 16:04 | `b6c6b1c` literature chart without Nielsen 2013 | git |
| 11 Oct 19:38 | `Evaluation Files.zip` assembled | zip listing |
| **12 Oct** | Mid-sem evaluation (Part 1: Amartya presented features + leakage slides). Bhavya's slides: **Unknown — ask** | Part 1 |
| 20 Nov | S-B2 starts. Push of `a2847fa`/`b6c6b1c` fails: 403 "denied to Shadow0506" twice; succeeds after the collaborator invite is accepted. README updated and pushed (`9c924d8`). Section A of the end-term form drafted | S-B2 |
| **26 Nov 14:20 → 18:21** | User asks to complete the project. Venv found unusable through `python` (alias to Homebrew 3.14) and `asdgnn` not installed → run as `PYTHONPATH=src .venv/bin/python`. 85/85 tests. Trial GCN 5-fold (36 s/fold). Queue: GNN sanity → GCN/GAT/mlp_graph → pop_gcn → ComBat → hybrid → explain → tables/figures. Restarted once for 5 seeds. Pop GCN and ComBat reruns done by hand. `8f9740e` committed 18:21 | S-B2 |
| 26 Nov 18:21 → 30 Nov | Push of `8f9740e` fails: "could not read Username" (Keychain −25320 / non-interactive), then "connection reset by peer"; succeeds on 30 Nov | S-B2 |
| 30 Nov 18:53 | Amartya commits Part 1 (`50a0b3e`) | git |
| 30 Nov | Part 2 written (this) | S-B2 |

---

## P2-10. What was tried and failed in Part 2

| Attempt | What happened | What was done / learned |
|---|---|---|
| GCN k-fold with CLI defaults | Ran 10 folds (1 seed), 0.607 ± 0.066 — not pairable with 50-fold baselines | Killed queue, deleted run `8db69c0882b6_0` (never committed), reran with `--n-seeds 5` → 0.589. **Lesson:** CLI default `--n-seeds 1` (Part 1 B4) bites every new model |
| Population GCN, CLI defaults | 0.522 k-fold / 0.504 LOSO; per-fold bal_acc exactly 0.500 with sensitivity 0 in many folds; best epochs 0–6 | Deleted `4cd60352adec_0`, `66b0052658ab_0` (never committed); reran with YAML values → 0.518 / 0.516. Hyperparameters were not the problem. **Unscaled node features (B6)** remain the prime suspect; AUC ≈ 0.60 shows ranking signal that collapses at threshold 0.5 |
| Population GCN without the site term | 0.541 LOSO; **0 isolated test nodes** with or without site | The "held-out site gets disconnected" explanation does not apply here |
| ComBat + logreg under LOSO, `passthrough` | **0.500 ± 0.000** — sensitivity 0, specificity 1 in all 19 folds (the unseen site is left unharmonised, so its features are shifted) | Kept as a documented failure; `reference` → 0.579, still 6.6 points below no harmonisation. Matches the pilot (Part 1 §8.1) |
| Running reruns from a shell loop | zsh does not word-split `$R`/`$H` variables → commands silently did nothing | Wrote commands out in full. Not a code bug, but cost time |
| `make smoke` with an interpreter path containing spaces | `make: …/Data/College: No such file or directory` | `$(PY)` unquoted in the Makefile (P2-B6); used a symlink |
| `git push` (20 Nov) | 403 for Shadow0506 | Collaborator invite accepted → OK |
| `git push` (26 Nov) | Keychain error −25320 from the non-interactive session; then network reset | Succeeded 30 Nov |

---

## P2-11. Known bugs & issues found in Part 2

(Part 1 §11 B1–B13 all still apply; none were fixed.)

| # | Sev. | Issue | Where | How to reproduce | Workaround |
|---|---|---|---|---|---|
| **P2-B1** | **High** | Presentation figures and demo notebook select runs by `(model, protocol)` — the bug class Part 1 calls bugs 4–6. With ComBat logreg runs now on disk, the dict keeps the **ComBat-passthrough** runs: `('logreg','kfold') → 065819dbf078_0` (combat), `('logreg','loso') → 0fece651bd75_0` (combat, 0.500) **[Verified 30 Nov]** | `scripts/07_baseline_figures.py` (`runs[(b["model"], b["protocol"])] = b`); `build_baseline_notebook.py` §5 (`next(b for b in blobs if model=="logreg" and protocol=="loso")`) and §4 (tabulates every run, including GNNs, under "model") | `make baseline-report` | Filter `config.harmonize == "none"` and `conn_kind == "correlation"`; or use `viz/tables.CONFIG_KEYS`. **Do not re-run before fixing.** The committed PNGs and notebook outputs (11 Oct) are correct |
| **P2-B2** | **High** | **CI has never run.** The workflow is `asd-gnn/.github/workflows/ci.yml`; GitHub only reads `.github/workflows/` at the repository root. GitHub API: `total_count: 0` workflow runs; repo is **public** **[Verified 30 Nov]** | repo layout | Look at the Actions tab | Move the folder to the repo root and add `working-directory: asd-gnn`. Until then, do not describe CI as part of the validation |
| **P2-B3** | Med | `ruff check src tests scripts notebooks` fails: **7 errors** (6 × E402, 1 × I001), all in `notebooks/baselines.ipynb` cell 2 (imports after `os.chdir`). Clean before `a2847fa` | `notebooks/baselines.ipynb` | `ruff check … notebooks` | `# noqa: E402` in the builder, or exclude the notebook. CI would fail at its lint step if it ran |
| **P2-B4** | Med | `notebooks/results.ipynb` is stale: generated 5 Sep on Amartya's Mac from the **36 pilot runs (871 cohort)**; it even prints `/Users/amartyapanigrahi/Desktop/…/results/runs` | `notebooks/results.ipynb` | Open it | `make notebook` (not run in Part 2). Do not quote numbers from it |
| **P2-B5** | Med | `make baselines` / `make graphs` do not pass `--n-seeds 5`, so they reproduce **10-fold**, not the committed 50-fold results; README's "Reproduce Table 1: `make setup data features baselines tables`" therefore gives different numbers | `Makefile` | Run it and compare `n_folds` | Add `--n-seeds 5` to the k-fold calls |
| **P2-B6** | Low | `$(PY)` is unquoted in the Makefile → any interpreter path with spaces breaks every target (this project lives under `College Work/Major Project`) | `Makefile` | `make smoke PY="<path with spaces>"` | Symlink, or activate the venv |
| **P2-B7** | Low | Environment on Bhavya's Mac: `asdgnn` not installed into `.venv`; `python` is aliased to Homebrew 3.14 → `ModuleNotFoundError: numpy` / `asdgnn` | local env | `python scripts/02_run_experiment.py --help` | `PYTHONPATH=src .venv/bin/python …` or `uv pip install -e .` |
| **P2-B8** | Low | Version drift: environment that produced all 846 runs has torch 2.14.1 / sklearn 1.9.1 / nilearn 0.14.1, README "verified working set" lists 2.13.0 / 1.8.0 / 0.14.0 | README | `pip list` | Update the table |
| **P2-B9** | Low | `table_loso.md` shows **two identical-looking `pop_gcn` rows** (0.541 and 0.516) because `pheno_terms` is not in `CONFIG_KEYS`; and `table_protocol_comparison.md` averages them into a "LOSO 0.528" that corresponds to no run | `viz/tables.py` | Read the table | Report the two runs separately (default = `64a74e867ef8_0`, no-site = `e65989e00db1_0`); stats correctly exclude the non-default run |
| **P2-B10** | Low | `logreg combat reference` has no k-fold twin → `nan` row in the protocol comparison | tables | — | Ignore / explain |
| **P2-B11** | Info | M10's README closing condition "single-batch overfit 100%" was never checked on real data; the README's "(label shuffle 0.505)" for M10 is the **classical** pipeline's shuffle — there is no GNN label-shuffle test in `--gnn-sanity` | README / `02_run_experiment.py` | Read `sanity.json` keys | Say so in the report |

Search for TODO/FIXME/HACK/XXX/`skip` in Part 2 files: none **[Verified]**.

---

## P2-12. Limitations (additional to Part 1 §12)

- **Single run per configuration for every GNN** (one training seed per fold; 5 split seeds for k-fold). No hyperparameter search for any model; GCN/GAT used CLI defaults (lr 1e-3, patience 20, hidden 64, 2 layers, top-10% edges).
- **Inconsistent hyperparameter provenance**: pop_gcn used its YAML values by hand; every other model used argparse defaults (B1).
- **Hybrid and explainability are 5-fold, 1 seed** — not comparable fold-by-fold with the 50-fold runs; the corrected t-test refuses those pairs.
- **Edge-free control is not a fair control** (B5), so the GNN-vs-control gap cannot be read as "what topology contributes".
- **Explainability cannot be interpreted anatomically**: CC200 regions have no names in nilearn, and the exported names (`CC200_005`, …) are **post-QC positions**, not original parcel numbers (B7).
- **Literature comparison mixes metrics** (published accuracy vs our balanced accuracy) and is not reproducible from the repo.
- **All Part 2 compute on one laptop (MPS)**; runtimes are not representative of a GPU server.
- **The M8 runs carry git `8e18375` and the M9–M14 runs `9c924d8`** — the library code is identical between them, so this is provenance only, not a code difference **[Verified]**.

---

## P2-13. Shortcomings & technical debt introduced in Part 2

- Model-name keying in `07_baseline_figures.py` and the notebook builder (P2-B1) — repeats a bug class the team had already fixed once.
- Hard-coded model list/order/colours (`ORDER = ["logreg","svm","rf","ridge"]`) and axis limits (`set_ylim(40, 80)`, `30–90` for per-site) in `07_baseline_figures.py`.
- The literature chart has no generator script or source table in the repo.
- Makefile not updated to the seeds actually used (P2-B5); README "Reproduce" instructions therefore inaccurate.
- `results/` force-added despite `.gitignore` — anyone running `make clean` (`rm -rf results/runs/*.json …`) deletes tracked evidence.
- README milestone table edited with `sed` in S-B2; M1 claims CI.
- No tests for `07_baseline_figures.py` or the notebook builder.
- `results/qc/sanity.json` is overwritten in place by `--sanity`/`--gnn-sanity` (it now holds both sets of keys).

---

## P2-14. Testing & results (report-grade numbers)

### P2-14.1 Tests run on 30 Nov 2026 on Bhavya's Mac at `50a0b3e` **[Verified]**

| Command | Result |
|---|---|
| `PYTHONPATH=src .venv/bin/python -m pytest tests/ -q` | **85 passed** in 17.0 s |
| `pytest tests/test_no_leakage.py -q` | **14 passed** |
| `ruff check src tests scripts notebooks` | **7 errors** (P2-B3) — Part 1's "all checks passed" was on `8e18375`, before the notebook existed |
| `make smoke` (on a `git archive HEAD` copy, interpreter via a symlink) | **exit 0, 39 s**; synthetic label shuffle PASS 0.531; SVM k-fold 0.543 ± 0.044, LOSO 0.478 ± 0.054; explain Spearman 0.869; hybrid 0.539. Synthetic numbers ≈ 0.5 by design — never quote them |
| GitHub Actions | **never executed** (P2-B2) |

### P2-14.2 Sanity checks on the 846 cohort (`results/qc/sanity.json`) **[Verified]**

| Check | Value | Reading |
|---|---|---|
| Label shuffle (classical pipeline, 5-fold) | **0.505** | PASS — no leakage detectable |
| Real labels (same quick run) | 0.667 | +0.162 over shuffle |
| Sex control | 0.588 | weak sex signal in connectivity |
| Site control (**binary PITT vs rest**, B11) | 0.638 | site information present; not a multi-site test |
| Connectivity fit size | 676 / 846 | fitted on train only — PASS |
| Mean node degree | 17.8 | inside 10–40 — PASS |
| GCN, 1 fold, small config | 0.612 | |
| Same with random node features | 0.483 | features matter |
| "Empty graph" (= `mlp_graph`, B5) | 0.537 | not a fair no-edge model |

### P2-14.3 Main results — balanced accuracy, mean ± SD across folds **[Verified: `results/tables/table_*.md`]**

**Stratified 10-fold × 5 seeds (50 folds; hybrid 5 folds):**

| Model | Bal. acc. | Acc. | AUC | Sens. | Spec. |
|---|---|---|---|---|---|
| Logreg + ComBat | 0.652 ± 0.050 | 0.654 | 0.706 | 0.631 | 0.674 |
| **Logistic regression** | **0.647 ± 0.044** | 0.649 | 0.699 | 0.616 | 0.678 |
| Random forest | 0.639 ± 0.052 | 0.648 | 0.699 | 0.513 | 0.764 |
| SVM (linear) | 0.635 ± 0.047 | 0.637 | 0.686 | 0.608 | 0.662 |
| Ridge | 0.608 ± 0.051 | 0.611 | 0.651 | 0.578 | 0.639 |
| Hybrid (stage-wise, 5 folds) | 0.594 ± 0.046 | 0.604 | 0.629 | 0.455 | 0.732 |
| GCN | 0.589 ± 0.046 | 0.591 | 0.647 | 0.573 ± 0.227 | 0.606 ± 0.217 |
| GAT | 0.588 ± 0.040 | 0.589 | 0.636 | 0.580 ± 0.231 | 0.597 ± 0.219 |
| Population GCN | 0.518 ± 0.034 | 0.546 | 0.608 | 0.151 | 0.886 |
| Edge-free control | 0.510 ± 0.033 | 0.506 | 0.534 | 0.564 ± 0.426 | 0.456 ± 0.431 |

**Leave-one-site-out (19 folds):**

| Model | Bal. acc. | Acc. | AUC | Sens. | Spec. |
|---|---|---|---|---|---|
| **Logistic regression** | **0.645 ± 0.094** | 0.652 | 0.693 | 0.597 | 0.693 |
| Random forest | 0.629 ± 0.069 | 0.631 | 0.724 | 0.480 | 0.779 |
| SVM (linear) | 0.615 ± 0.089 | 0.622 | 0.680 | 0.584 | 0.645 |
| Ridge | 0.598 ± 0.096 | 0.600 | 0.621 | 0.551 | 0.645 |
| GCN | 0.597 ± 0.089 | 0.580 | 0.649 | 0.615 | 0.579 |
| Hybrid (stage-wise) | 0.591 ± 0.085 | 0.591 | 0.650 | 0.513 | 0.669 |
| Logreg + ComBat (`reference`) | 0.579 ± 0.047 | 0.608 | 0.686 | 0.207 | 0.951 |
| GAT | 0.568 ± 0.049 | 0.547 | 0.625 | 0.714 | 0.423 |
| Population GCN, no site term | 0.541 ± 0.080 | 0.550 | 0.617 | 0.389 | 0.694 |
| Population GCN (default) | 0.516 ± 0.027 | 0.522 | 0.602 | 0.204 | 0.827 |
| Edge-free control | 0.514 ± 0.058 | 0.547 | 0.537 | 0.171 | 0.857 |
| Logreg + ComBat (`passthrough`) | 0.500 ± 0.000 | 0.541 | 0.683 | 0.000 | 1.000 |

The large sensitivity/specificity SDs for GCN/GAT/edge-free (± 0.2–0.4) mean individual folds swing
between predicting mostly-ASD and mostly-TC: thresholding at 0.5 is unstable for these models.

**k-fold → LOSO drop (default configs):** logreg 0.002 · RF 0.009 · SVM 0.020 · ridge 0.010 ·
hybrid 0.002 · GCN −0.008 · GAT 0.020 · pop_gcn −0.010 (mixes two LOSO runs, P2-B9) · edge-free −0.004.

### P2-14.4 Statistics — read the Holm-adjusted values **[Verified: `results/tables/stats_*.json`]**

36 default-config pairs per protocol. DeLong on pooled out-of-fold AUC (846 paired subjects) and the
Nadeau–Bengio corrected resampled t-test on fold-wise balanced accuracy, each Holm-corrected.
Holm-significant: k-fold **18/36 DeLong, 20/28 t-test**; LOSO **21/36 DeLong, 2/36 t-test**.

| Comparison | Protocol | ΔAUC (DeLong) | DeLong p (raw → Holm) | t-test Δbal.acc | t-test p (raw → Holm) |
|---|---|---|---|---|---|
| GCN vs logreg | k-fold | −0.056 | 0.0048 → **0.077** | −0.058 | <0.001 → **0.0003** |
| GCN vs logreg | LOSO | −0.085 | 0.0001 → **0.003** | −0.048 | 0.23 → **1.0** |
| GCN vs edge-free | k-fold | +0.138 | 2e-8 → **<0.001** | +0.079 | <0.001 → **<0.001** |
| GCN vs edge-free | LOSO | +0.072 | 0.009 → **0.12** | +0.083 | 0.036 → **0.79** |
| GAT vs edge-free | k-fold | +0.102 | 1.4e-5 → **<0.001** | +0.078 | <0.001 → **<0.001** |
| GAT vs edge-free | LOSO | +0.085 | 0.0016 → **0.027** | +0.054 | 0.021 → **0.56** |
| GAT vs GCN | k-fold | −0.037 | 0.064 → 0.58 | −0.001 | 0.94 → 1.0 |
| logreg vs SVM | k-fold | +0.013 | <0.001 → **<0.001** | +0.012 | 0.016 → 0.13 |
| logreg vs RF | k-fold | +0.006 | 0.74 | +0.008 | 0.47 |
| hybrid vs logreg | k-fold | −0.066 | 0.0019 → **0.038** | — (fold structures differ, skipped) | — |
| GCN vs pop_gcn | LOSO | +0.072 | 0.014 → 0.15 | +0.081 | 0.018 → 0.52 |

**How to describe this honestly:** under k-fold, GCN is worse than logistic regression by the
corrected t-test (Holm p = 0.0003) but only borderline by DeLong (Holm p = 0.077); under LOSO the
reverse. Under LOSO, with 19 folds, the corrected t-test has very little power (2/36 significant).
"GNNs beat the edge-free control" holds under k-fold but is **not significant under LOSO after
correction**, and the control itself is weak (B5).

### P2-14.5 Per-site LOSO balanced accuracy (largest site first) **[Verified: run JSONs]**

| Site (n) | Logreg | GCN | GAT | Hybrid |
|---|---|---|---|---|
| NYU (172) | 0.649 | 0.577 | 0.609 | 0.627 |
| UM_1 (86) | 0.553 | 0.648 | 0.562 | 0.657 |
| USM (67) | 0.705 | 0.617 | 0.562 | 0.617 |
| UCLA_1 (64) | 0.634 | 0.648 | 0.664 | 0.607 |
| PITT (50) | 0.553 | 0.500 | 0.603 | 0.530 |
| MAX_MUN (46) | 0.496 | 0.646 | 0.601 | 0.583 |
| TRINITY (44) | 0.582 | 0.445 | 0.469 | 0.497 |
| YALE (41) | 0.683 | 0.762 | 0.661 | 0.687 |
| UM_2 (34) | 0.780 | 0.579 | 0.548 | 0.656 |
| KKI (33) | 0.571 | 0.554 | 0.536 | 0.452 |
| LEUVEN_1 (28) | 0.750 | 0.607 | 0.571 | 0.643 |
| LEUVEN_2 (28) | 0.656 | 0.740 | 0.573 | 0.646 |
| OLIN (28) | 0.643 | 0.571 | 0.500 | 0.679 |
| SDSU (27) | 0.671 | 0.701 | 0.539 | 0.697 |
| SBL (26) | 0.524 | 0.440 | 0.536 | 0.530 |
| STANFORD (25) | 0.596 | 0.571 | 0.612 | 0.510 |
| UCLA_2 (21) | 0.855 | 0.605 | 0.564 | 0.664 |
| CALTECH (15) | 0.600 | 0.650 | 0.550 | 0.550 |
| CMU (11) | 0.750 | 0.483 | 0.533 | 0.400 |

Range for logreg 0.496 (MAX_MUN) – 0.855 (UCLA_2). No model is best on every site; GCN wins on 7 of 19.

### P2-14.6 Hybrid attribution and explainability

- Hybrid k-fold: encoder alone 0.576 → + population graph **0.594**; LOSO: 0.586 → **0.591** (`06_hybrid.py` log, S-B2).
- GAT attention, k-fold, 5 folds (fold bal. acc. 0.519 / 0.589 / 0.573 / 0.562 / 0.521, mean ≈ 0.553 — lower than the 50-fold GAT run because this script trains its own 5-fold models **[Verified: `fold_bal_acc`]**): mean pairwise Spearman **0.959**, **18 ROIs** in the top-20 in ≥ 80% of folds. Top-5 by mean importance: positions 5, 103, 67, 175, 11 (exported as `CC200_005` … — post-QC positions, B7). Files: `results/explain/roi_importance.json`, `results/figures/top_rois.png`, `roi_stability.png`.
- Very high stability (0.96) partly reflects that attention by source node tracks graph structure, which is near-identical across folds — stability ≠ biological validity **[Inferred]**.

### P2-14.7 Runtimes (Bhavya's Mac, `runtime_sec` in run JSONs)

| Run | Time |
|---|---|
| SVM k-fold / LOSO | 64 s / 2,032 s |
| Logreg k-fold / LOSO | **9,699 s (2.7 h)** / 1,171 s |
| Ridge k-fold / LOSO | 5,227 s / 588 s |
| RF k-fold / LOSO | 822 s / 28 s |
| GCN k-fold / LOSO (MPS) | 2,486 s / 1,257 s |
| GAT k-fold / LOSO (MPS) | 5,789 s / 1,735 s |
| Edge-free k-fold / LOSO | 284 s / 122 s |
| Pop GCN k-fold / LOSO | 211 s / 83 s |
| Logreg + ComBat k-fold / LOSO | 48 s / 20–45 s |
| Hybrid k-fold (5) / LOSO | 292 s / 1,270 s |

Why logreg k-fold took 2.7 h but logreg+ComBat 48 s: **Unknown — ask** [Inferred: solver
convergence on un-harmonised features, or machine sleep/contention during the overnight 9 Oct run].

### P2-14.8 Comparison with the pilot (Part 1 §14.3)

Same qualitative picture: full-matrix linear models > GNNs > population GNN ≈ edge-free ≈ chance;
ComBat passthrough collapses to 0.500 under LOSO in both. The pilot's best SVM k-fold 0.674 (871,
1 seed) vs 0.635 here (846, 5 seeds) — different cohort and seeds, so not a like-for-like change.

---

## P2-15. Setup & running — as it actually works on Bhavya's Mac

```bash
cd "~/Data/College Work/Major Project/Major-Project/asd-gnn"
export PYTHONPATH=src                # asdgnn is not installed in .venv (P2-B7)
PY=.venv/bin/python                  # NOT `python` — zsh alias to Homebrew 3.14

$PY -m pytest tests/ -q              # 85 passed
$PY -m pytest tests/test_no_leakage.py -q   # 14 passed

# Data (already on disk, 433 MB): 00_download → 01_build_features (default --min-timepoints 100 → 846)
$PY scripts/02_run_experiment.py --sanity
$PY scripts/02_run_experiment.py --gnn-sanity

# Exactly the committed runs:
for m in svm logreg ridge rf gcn gat mlp_graph; do
  $PY scripts/02_run_experiment.py --model $m --protocol kfold --n-seeds 5
  $PY scripts/02_run_experiment.py --model $m --protocol loso
done
$PY scripts/02_run_experiment.py --model pop_gcn --lr 0.005 --patience 50 --epochs 300 --protocol kfold --n-seeds 5
$PY scripts/02_run_experiment.py --model pop_gcn --lr 0.005 --patience 50 --epochs 300 --protocol loso
$PY scripts/02_run_experiment.py --model pop_gcn --lr 0.005 --patience 50 --epochs 300 --protocol loso --pheno-terms sex,age
$PY scripts/02_run_experiment.py --model logreg --harmonize combat --protocol kfold --n-seeds 5
$PY scripts/02_run_experiment.py --model logreg --harmonize combat --protocol loso                          # passthrough → 0.500
$PY scripts/02_run_experiment.py --model logreg --harmonize combat --unseen-site reference --protocol loso
$PY scripts/06_hybrid.py --protocol kfold && $PY scripts/06_hybrid.py --protocol loso
$PY scripts/05_explain.py --model gat --method attention
$PY scripts/03_aggregate_results.py && $PY scripts/04_make_figures.py
# DO NOT run `make baseline-report` until P2-B1 is fixed.
```

Fragile: Makefile with paths containing spaces (P2-B6); `make baselines/graphs` give 10-fold (P2-B5);
`make clean` deletes tracked results; total wall time for the list above ≈ 10 h on this Mac (logreg
k-fold alone 2.7 h). **Env vars:** none needed besides `PYTHONPATH`. No secrets.

**Git/push:** the Mac's GitHub credential is account **Shadow0506** (classic token in macOS
Keychain), a collaborator on `XSoloLevelerX/Major-Project`. Pushes from a non-interactive session
can fail with Keychain error −25320; push from a normal Terminal.

---

## P2-16. Dependencies & external services (Part 2 additions)

| Service | Use | Risk |
|---|---|---|
| GitHub `XSoloLevelerX/Major-Project` (**public**) | Code + force-added results; mentors check it | Owner-controlled; collaborators: at least Shadow0506 (Bhavya) and Amartya's account. CI not active (P2-B2) |
| macOS Keychain credential | Push | Non-interactive sessions can't read it |
| WhatsApp | How the end-term form arrived | — |
| Claude Code (Claude Opus 5.5) | S-B1, S-B2 | Must be declared on the form |

---

## P2-17. Security & privacy (Part 2 additions)

- The repo is **public** and now includes 22 run JSONs with ABIDE `SUB_ID`s, labels and predictions. ABIDE subject IDs are already public and de-identified, and no imaging data is committed (`data/` except `splits.json` is ignored) — consistent with the ABIDE terms **[Verified]**. `splits.json` (SUB_IDs + fold membership) is also public.
- No tokens, keys or passwords in the repo or in this document **[Verified]**. The GitHub account names above are already visible on GitHub.
- Team member names and SIDs appear in Part 1's header; the repo is public — confirm the team is comfortable with that.

---

## P2-18. Future work — prioritised (merges with Part 1 §18)

| P | Item | Why |
|---|---|---|
| P0 | Fix P2-B1 before any slide regeneration | Otherwise slides silently show ComBat 0.500 as "logistic regression" |
| P0 | Fair edge-free control (B5) and standardised population features (B6); rerun `mlp_graph`, `pop_gcn` | Two headline comparisons currently rest on broken controls |
| P0 | Correct the README statements in §P2-23.2 | The repo is what mentors read |
| P1 | Move CI to the repo root; fix the 7 ruff errors (P2-B2, P2-B3) | "CI" is claimed but never ran |
| P1 | `make notebook` to regenerate `results.ipynb` on the 846 runs (P2-B4) | Current notebook shows the pilot |
| P1 | Hybrid and explain with `--n-splits 10 --n-seeds 5`; GCN/GAT with ≥3 training seeds | Pairable statistics |
| P1 | Wire YAML configs or delete them (B1); add `--n-seeds 5` to the Makefile (P2-B5) | Reproducibility |
| P1 | Edge-density ablation (Part 1's top recommendation) | Directly tests why GNNs lose |
| P2 | ROI labels from kept parcels (B7) or switch explainability to AAL/HO | Anatomical claims |
| P2 | Reproducible literature table + chart with a protocol and metric column | The paper's core argument |
| P3 | ABIDE II, end-to-end adversarial hybrid sweep, M12 grid | As planned |

**What Part 2 would do differently:** run everything through a single script that passes every
parameter explicitly and checks `n_folds` before starting; never key results by model name; check
GitHub Actions actually runs before claiming CI; apply Holm-adjusted p-values from the start.

---

## P2-19. Material for the final report (Part 2)

### P2-19.1 Key achievements
1. Report-grade, **paired** evaluation of 10 model configurations on one 846-subject cohort with shared splits (50-fold k-fold, 19-fold LOSO), 22 run files with per-subject probabilities.
2. A linear baseline at **64.7% / 64.5%** balanced accuracy with almost no LOSO drop — in line with careful published linear baselines (Abraham 2017 ~67%, Heinsfeld 2018 SVM ~65%) **[literature values as plotted in `literature_dotplot.png`; not re-verified against the papers]**.
3. Clear, reproducible negative findings: brain-graph GNNs ~59%, population GCN ≈ chance, ComBat useless or harmful under LOSO, hybrid ≈ GNN.
4. Mid-sem deliverables: slide figures, live demo notebook with on-stage label-shuffle check, literature comparison.

### P2-19.2 Challenges overcome
| Challenge | Resolution |
|---|---|
| ComBat cannot harmonise an unseen site | Ran declared policies; documented the passthrough collapse (0.500) and the reference result (0.579) |
| Fold-structure mismatch between new models and baselines | Re-ran every k-fold model with 5 seeds so all tests are paired on 846 subjects |
| Population GCN predicting one class | Ruled out hyperparameters and site disconnection experimentally; isolated unscaled features as the remaining suspect |
| Repo access and environment friction | Collaborator access; explicit interpreter and `PYTHONPATH` |

### P2-19.3 Lessons learned (Part 2)
1. A linear model on the full connectivity vector is a hard baseline; sparsified-graph GNNs lose ~5 points of balanced accuracy at this sample size.
2. Under leakage-free evaluation, the k-fold → LOSO gap is small (≤ 2 points) — the large collapse in the literature is not reproduced here.
3. Harmonisation that needs per-site parameters is fundamentally awkward for unseen sites.
4. Multiple-comparison correction changes conclusions — always quote Holm-adjusted p-values.
5. Controls must be fair before their gaps mean anything.
6. "Tests pass" is not "CI runs".

### P2-19.4 End-term mentor form — Section A as drafted in S-B2 (26 Nov) and the caveats

Drafted values: Group 26271; session 25262; title "Brain Connectivity Graphs & Graph Neural
Networks for Autism Spectrum Disorder (ASD) Classification from Resting-State fMRI"; mentor
Prof. Amandeep Kaur; SDG **3 Good Health and Well-being**; modules (i) data pipeline + QC, (ii)
connectivity, brain graphs, leakage-safe k-fold/LOSO, (iii) classical baselines, (iv) GCN, GAT,
population GCN, hybrid, ComBat, attention explainability; testing keywords: 10-fold × 5 seeds, LOSO,
paired comparison vs edge-free control and baselines; pytest (85), **GitHub Actions CI**, leakage
tests, label-shuffle, DeLong, corrected t-test; ABIDE-I 846 subjects; metrics bal. acc. (logreg
64.7%, GCN 58.9%), AUC, sens, spec, F1, MCC; runtimes (GCN 42 min, GAT 1.6 h, logreg 2.7 h);
AI tools: Claude / Claude Code.

**Corrections needed before submission [Verified 30 Nov]:**
- Remove "GitHub Actions CI" as a validation tool — it has never run (P2-B2).
- "Paired comparison against an edge-free MLP control" — the control is weak (B5); say "against classical baselines".
- Team SIDs/names/branch and project type were left for the team to fill (Part 1's header has SIDs).
- AI declaration should name **both** Claude Sonnet 5 (Amartya's build sessions) and Claude Opus 5.5 (Bhavya's sessions), plus claude.ai for the design sessions (Part 1 §0).

---

## P2-20. Open questions (Part 2)

1. Who made the Method Walkthrough PDF and the 12 Oct mid-sem deck? Which slides did Bhavya present? Panel feedback?
2. Why the 846 cohort (default 100) for M8 rather than the pilot's 871 — conscious decision or default? (Part 1 C1.)
3. Why was Nielsen 2013 dropped from the literature chart ("review refresh")? Where are the literature numbers sourced from (exact tables/pages)?
4. Why did logreg k-fold take 2.7 h (vs 48 s with ComBat)?
5. Was the S-B1 transcript exported anywhere? Was the mid-sem deck file saved anywhere?
6. Should P2-B1, B5, B6 be fixed and rerun before the final report, or reported as limitations?
7. Is the team happy with names/SIDs in a public repo (Part 1 header)?
8. Who owns `XSoloLevelerX`? (Amartya? — commits are authored "Amartya".)
9. Submission deadline for the end-term form and final report.

---

## P2-21. Glossary additions

| Term | Meaning |
|---|---|
| 846 cohort | ABIDE I CC200 after `--min-timepoints 100`; all report-grade runs |
| 10-fold × 5 / 50 folds | StratifiedKFold(10) repeated with 5 split seeds |
| `passthrough` / `reference` | ComBat policies for an unseen site: leave unharmonised / map to the pooled reference |
| Holm-adjusted p (`p_adj`) | Multiple-comparison-corrected p in `stats_*.json` (`delong_holm`, `ttest_holm`) |
| `baseline-report` | Make target producing slide figures + executing the demo notebook |
| `Evaluation Files/` | 11 Oct mid-sem hand-off pack outside the repo (M8 only) |
| Shadow0506 / XSoloLevelerX | Bhavya's GitHub account / repo owner account |
| S-B1, S-B2 | Bhavya's Claude Code sessions (Oct, lost; Nov, this one) |

---

## P2-22. Chat history digest — Bhavya's sessions

### S-B1 — Claude Code, ~8–11 Oct 2026 (transcript lost)
Reconstructed: venv + data on 9 Oct ~00:50–01:37; M8 runs overnight 9 Oct; 07 figure script,
notebook builder, literature chart; commits `a2847fa`, `b6c6b1c` on 11 Oct; `Evaluation Files.zip`
11 Oct 19:38. Decisions BD1–BD6. Nothing else known.

### S-B2 — Claude Code `beaece8e`, 20 → 30 Nov 2026 (this session)

| Date | Worked on | Decisions / problems | Outcome |
|---|---|---|---|
| 20 Nov | "What's latest, is it pushed?" | Found `a2847fa`, `b6c6b1c` local only (ahead 2) | — |
| 20 Nov | Push | 403 "denied to Shadow0506" ×3; diagnosis: not a collaborator (fine-grained token hypothesis ruled out by user: classic token) → invite accepted | Pushed `b6c6b1c` |
| 20 Nov | README | Added M8 results, `baseline-report`, layout, M8 done | `9c924d8` pushed |
| 20 Nov | Mentor form Section A | First draft listing only completed modules; warned not to claim GNNs | Draft 1 |
| 26 Nov | "Is everything completed? If not, complete it" | Found M9–M14 un-run; venv/alias issue; trial timing; queued runs; BD9–BD16 | 18 runs present after session |
| 26 Nov | User: "fill step A … we'll mark everything as complete" | Drafted with GNN results marked pending; then condensed version (one line per module, keywords, SDG 3, 3-line SDG link) | Draft 2–3 |
| 26 Nov | Results | GCN 0.589/0.597, GAT 0.588/0.568, edge-free 0.510/0.514, pop GCN 0.518/0.516, ComBat 0.652/0.579, hybrid 0.594/0.591, explain Spearman 0.959; README M9–M14 section | `8f9740e` committed; push blocked (Keychain) |
| 30 Nov | Push retry | Succeeded | origin at `8f9740e` |
| 30 Nov | `context.md` request | Found 1 session only; stopped and reported missing sessions; user re-sent the request → proceeded; discovered Amartya's Part 1 (`50a0b3e`); appended Part 2; re-ran tests/lint/smoke; found P2-B1…B11 and the Holm issue | This document |

**Where S-B2 contradicts the current state or itself (flagged):**
- S-B2 told the user on 26 Nov that GCN/GAT "beat their edge-free control by ~8 points, so the graph structure adds real information (p < 0.01)". After Holm correction this holds for k-fold only, and the control is unfair (B5). **Superseded by §P2-14.4.**
- S-B2's form draft listed "GitHub Actions CI" — CI has never run (P2-B2).
- S-B2's README marks M10 "label shuffle 0.505" — that is not a GNN test (P2-B11).
- S-B2 called the population GCN "a negative result" without mentioning B6 (diagnosed in Amartya's session, not known in S-B2 at the time).
- S-B2 estimated the remaining runtime at 3–4 h; it was ~4 h — consistent.

---

## P2-23. Corrections to Part 1 and to the README

### P2-23.1 Part 1 statements that are now out of date or need nuance

| Part 1 says | Correction |
|---|---|
| §3 "CI (GitHub Actions) ✅ Done — lint → leakage suite → …" | Workflow exists but has **never executed** (wrong directory) — P2-B2 |
| §14.1 "`ruff` … All checks passed" | True at `8e18375`; **7 errors** at `HEAD` (P2-B3) |
| §11 B13 lists IDs `2076bae63db9`, `45933eb39267`, `a687b539cc2b`, `3a4ff8ca0dfd`, `bc288f9a38d0` as pilot IDs overwritten by 846 reruns | In the **repository** those IDs are Bhavya's 26 Nov 846 runs (GAT LOSO, GCN LOSO, edge-free LOSO, hybrid k-fold, hybrid LOSO). The overwrite happened on Amartya's machine; the pilot JSONs were never committed |
| §4 "everything ran on a MacBook CPU" | Pilot: Amartya's Mac. Part 2 runs: Bhavya's Mac, GNNs on **MPS** (`device=auto`) |
| §1 "12 Oct mid-sem presented M8 baselines on an 846-subject cohort" | Consistent with `Evaluation Files/` contents **[Verified]** |
| §8.1 ComBat reference 0.590 / transductive 0.588 (pilot, SVM) | On 846 with logreg: reference **0.579**; transductive not run |

### P2-23.2 README (`asd-gnn/README.md`, written in S-B2) — statements to fix

| README says (26 Nov) | Should say |
|---|---|
| "**Topology carries signal.** GCN and GAT beat the edge-free control … +0.072 (p = 0.009) LOSO; GAT … (both p < 0.002)" | Raw p-values. After Holm: significant under k-fold; under LOSO GCN p_adj 0.12 (DeLong) / 0.79 (t-test). And the edge-free control mean-pools features (B5), so the gap is not "what topology contributes" |
| "GCN vs logreg … (p = 0.005) k-fold, (p = 1e-4) LOSO" | Holm: k-fold DeLong 0.077 / t-test 0.0003; LOSO DeLong 0.003 / t-test 1.0 |
| "Sanity checks: … site control 0.638 — the site confound is real" | It is a binary PITT-vs-rest task (B11) |
| M1 "skeleton, env, CI — **done**" | CI never ran |
| M10 "label shuffle 0.505" | Classical pipeline shuffle; no GNN shuffle or real-data overfit check recorded |
| "Population GCN is near chance … Treat as a negative result" | Add: likely cause unscaled node features (B6), not tested |
| Version table (torch 2.13.0 …) | Part 2 runs used torch 2.14.1, sklearn 1.9.1, nilearn 0.14.1 |
| "Reproduce Table 1: `make setup data features baselines tables`" | Gives 10-fold results; needs `--n-seeds 5` (P2-B5) |

---

## P2 coverage check

**Re-checked against the repo tree on 30 Nov:** top level `asd-gnn/`, `context.md`; in `asd-gnn/`:
`.github/` (P2-B2), `configs/` (B1), `data/` (P2-7), `notebooks/` (P2-6, B3, B4), `results/`
(`runs`, `tables`, `figures`, `figures/presentation`, `qc`, `explain`, `runs_synthetic` — the last
holds 3 synthetic smoke-test runs committed in `57d9847`; never quote them), `scripts/00`–`07` (07 in P2-6), `src/asdgnn/*` (Part 1 §6; unchanged),
`tests/` (P2-14.1), `Makefile`, `pyproject.toml`, `environment.yml`, `README.md`. All covered.

**Sessions:** S-B1 (lost — reconstructed), S-B2 (covered in full). Amartya's sessions are in Part 1.

**Decisions:** BD1–BD18 here; D0–D34 in Part 1.

**Could not cover, and why:**
- S-B1 transcript (deleted by retention) → reasoning behind BD1, BD2, BD6 is inferred or unknown.
- The 12 Oct mid-sem deck file and who presented what for Bhavya — not on disk.
- Exact literature sources for `literature_dotplot.png` — no data file or script.
- Whether CI would pass beyond lint if it ran — not executable from here (smoke and tests pass locally).
