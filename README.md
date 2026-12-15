# JAMS: Joint, Adaptive Metamorphic Selector

Implementation and evaluation suite for **JAMS (Joint, Adaptive Metamorphic Selector)** against seven baseline metamorphic test selectors (`M1`–`M7`), two high-severity controls (`M3_high`, `M4_high`), and four ablations (`A1`–`A4`) on CIFAR-10 black-box image classifiers.

## Repository Layout

- `Containerfile` — Lean `ubuntu:26.04` image using `uv` exclusively (Python 3.12, CUDA 12.8 PyTorch).
- `pyproject.toml` & `uv.lock` — Pinned dependencies and strict `ruff` + `pylint` (10.00/10) configurations.
- `configs/` — YAML experiment configs (`assets.yaml`, `smoke.yaml`, `exp1_main.yaml`, `exp2_ablations.yaml`, `exp3_time_budget.yaml`, `human_val.yaml`).
- `src/jams/` — Core package (`seeding.py`, `data.py`, `transforms.py`, `features.py`, `models.py`, `validity.py`, `selectors.py`, `runner.py`, `metrics.py`, `figures.py`, `human_validation.py`).
- `scripts/` — CLI entrypoints (`check_gpu.py`, `prepare_assets.py`, `run_experiment.py`, `run_time_budget.py`, `aggregate_results.py`, `generate_figures.py`, `export_human_validation.py`, `score_human_validation.py`).
- `tests/` — Focused `pytest` suite (`test_splits.py`, `test_no_leakage.py`, `test_metrics.py`, `test_seeding.py`, `test_human_validation.py`).
- `reports/` — Committed reference outputs (`reports/summary/` tables, figures, `report.md`, and `human_validation_agreement.json`; `reports/human_validation/` blinded Exp 5 bundle, annotator sheets, and `proxy_key.csv`).

## Quickstart (Persistent Podman Container)

```bash
# 1. Build container image
podman build -t jams:latest -f Containerfile .

# 2. Start ONE persistent container with GPU access
podman run -d --name jams \
  --device nvidia.com/gpu=all \
  --security-opt=label=disable \
  --ipc=host \
  -v "$(pwd):/workspace" \
  jams:latest \
  sleep infinity

# 3. Verify GPU visibility and CUDA kernel execution
podman exec jams uv run python scripts/check_gpu.py

# 4. Run strict linting and formatting checks
podman exec jams uv run ruff check src scripts tests
podman exec jams uv run ruff format --check src scripts tests
podman exec jams uv run pylint src scripts tests

# 5. Run unit tests
podman exec jams uv run pytest -v

# 6. Run end-to-end smoke test (< 3 minutes)
podman exec jams uv run python scripts/run_experiment.py --config configs/smoke.yaml --seeds 0 1
podman exec jams uv run python scripts/aggregate_results.py --results-dir results --output-dir results/summary
```

## Full Experiment Suite

Run the commands below in order from the repository root after completing Quickstart steps 1–3. If you ran the Quickstart smoke test (step 6), clear `results/smoke` and `results/summary` first so smoke runs are not merged into Exp 4 tables.

```bash
# 0. Remove any prior Quickstart smoke-test outputs before running the full suite
rm -rf results/smoke results/summary

# Exp 0: Model fine-tuning, feature extraction, and severity calibration
podman exec jams uv run python scripts/prepare_assets.py --config configs/assets.yaml

# Exp 1: Main query-budgeted comparison & budget sweep (10 seeds)
podman exec jams uv run python scripts/run_experiment.py --config configs/exp1_main.yaml --seeds 0 1 2 3 4 5 6 7 8 9

# Exp 2: JAMS ablations (10 seeds)
podman exec jams uv run python scripts/run_experiment.py --config configs/exp2_ablations.yaml --seeds 0 1 2 3 4 5 6 7 8 9

# Exp 3: Wall-clock time-budgeted comparison (10 seeds; derives T_wall from Exp 1 M8 B1000)
podman exec jams uv run python scripts/run_time_budget.py --config configs/exp3_time_budget.yaml --seeds 0 1 2 3 4 5 6 7 8 9

# Exp 4: Regenerate all summary tables, statistical tests, figures, and report.md from raw files
podman exec jams uv run python scripts/aggregate_results.py --results-dir results --output-dir results/summary

# Exp 5a: Export blinded human-validation bundle (200 balanced main + 20 beyond-cap sentinels, 3 blank sheets)
podman exec jams uv run python scripts/export_human_validation.py --config configs/human_val.yaml
```

**Manual annotation step (required before Exp 5b):** Exp 5a exports blank `human_valid` columns in `results/human_validation/human_eval_sheet_annotator_{1,2,3}.csv` (running Exp 5b before filling them fails with `ValueError`). Have 3 independent annotators fill integer `0`/`1` labels following `results/human_validation/INSTRUCTIONS.md` without opening `proxy_key.csv`, then run Exp 5b and refresh `report.md`:

```bash
# Exp 5b: Score completed multi-annotator sheets (committed reference outputs omit --population-valid-rate)
podman exec jams uv run python scripts/score_human_validation.py \
  --annotated \
    results/human_validation/human_eval_sheet_annotator_1.csv \
    results/human_validation/human_eval_sheet_annotator_2.csv \
    results/human_validation/human_eval_sheet_annotator_3.csv \
  --key results/human_validation/proxy_key.csv \
  --output results/summary/human_validation_agreement.json

# Refresh figures and report.md so report.md includes the Exp 5b human-validation summary
podman exec jams uv run python scripts/generate_figures.py --summary-dir results/summary --results-dir results
```

### Reusing Committed Exp 5 Human Annotations

To skip Exp 5a and manual annotation and reproduce Exp 5b directly from the committed reference bundle under `reports/human_validation/`, run:

```bash
podman exec jams uv run python scripts/score_human_validation.py \
  --annotated \
    reports/human_validation/human_eval_sheet_annotator_1.csv \
    reports/human_validation/human_eval_sheet_annotator_2.csv \
    reports/human_validation/human_eval_sheet_annotator_3.csv \
  --key reports/human_validation/proxy_key.csv \
  --output results/summary/human_validation_agreement.json

podman exec jams uv run python scripts/generate_figures.py --summary-dir results/summary --results-dir results
```

> **Note on pairing keys and sheets:** Do not pair `reports/human_validation/human_eval_sheet_annotator_*.csv` with a freshly exported `results/human_validation/proxy_key.csv` unless both `proxy_key.csv` files match row-for-row on `source_idx`, `tau`, `s_bar`, `s_physical`, and `transform_seed`. `score_human_validation.py` only validates `sample_id` matching (`sample_001`..`sample_220`), so even a single proxy-prediction difference from re-trained Exp 0 models changes the sampled items and shuffle order and will silently produce invalid scores. To score a newly trained Exp 0 validity proxy against the committed human ratings without re-annotating, re-evaluate the new proxy on the exact 220 `(source_idx, tau, s_bar, s_physical, transform_seed)` samples from `reports/human_validation/proxy_key.csv` to build an updated key before running `score_human_validation.py`.

## Exp 5: Human Validation Audit

`configs/human_val.yaml` configures a blinded 220-sample audit sampled strictly from `eval_pool`:

- **Main audit (`200` samples):** Exactly balanced 50/50 (`100` `proxy_valid`, `100` `proxy_invalid`) across the 5 transforms (`20` valid + `20` invalid per transform) with no silent backfill.
- **Beyond-cap sentinel controls (`20` samples):** Shuffled extreme-severity transforms (`s_bar > 1.0`) evaluated without proxy filtering to directly measure proxy false acceptance on destroyed images.
- **Multi-annotator scoring (`3` independent annotators):** `scripts/score_human_validation.py` validates all annotator sheets against `proxy_key.csv` and reports inter-annotator agreement (Fleiss' kappa, pairwise Cohen's kappa, unanimous agreement), majority-vote and consensus-subset proxy metrics (agreement, Cohen's kappa, PABAK, MCC, precision, recall, specificity, FPR with 95% Wilson and deterministic bootstrap CIs), stratified breakdowns, sentinel false-acceptance rates, and optional Bayes prevalence reweighting (`--population-valid-rate`).

Completed Exp 5 reference outputs and summary metrics are committed under `reports/human_validation/`, `reports/summary/human_validation_agreement.json`, and `reports/summary/report.md`.
