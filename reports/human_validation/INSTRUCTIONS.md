# Experiment 5: Human Validation Instructions

The 100 blinded validation samples (Exp 5a) have been exported to this directory (`JAMS/results/human_validation/`). Manual annotation is the only remaining step required to complete Experiment 5 (Exp 5b).

## Files in This Directory

- `images/sample_001.png` ... `images/sample_100.png` — 100 blinded side-by-side panels showing `(Original | Transformed)` with the sample ID and ground-truth CIFAR-10 class label in the top banner.
- `human_eval_sheet.csv` — The annotation sheet to fill in (`sample_id,true_class,human_valid`).
- `proxy_key.csv` — **Do not open until after you finish annotating `human_eval_sheet.csv`** so your ratings remain blinded to the 3-model validity proxy decisions, transformation types, and severity bands.

## Step 1: Annotate All 100 Samples

1. Open `human_eval_sheet.csv` in a spreadsheet editor (Excel, LibreOffice Calc, VS Code CSV editor, etc.) or plain text editor.
2. For each row `sample_001` through `sample_100`, open the corresponding image `images/sample_XXX.png`.
   - Left image: original CIFAR-10 image.
   - Right image: transformed image.
   - Top banner: sample ID and ground-truth class (`true_class`).
3. Fill in the `human_valid` column with:
   - `1` (**Valid**): The transformed image on the right still preserves the semantic identity of `true_class` (a human can still reasonably recognize it as that class, even if degraded/transformed).
   - `0` (**Invalid**): The transformation destroyed or altered the semantic content so much that the right image is no longer recognizably `true_class`.
4. Save `human_eval_sheet.csv` in place (preserving the header `sample_id,true_class,human_valid` and integer `0`/`1` values with no extra columns or renamed IDs).

## Step 2: Run Exp 5b (Score Agreement)

Once `human_eval_sheet.csv` is saved, run the scoring script inside the persistent `jams` Podman container:

```bash
podman exec jams uv run python scripts/score_human_validation.py \
  --annotated results/human_validation/human_eval_sheet.csv \
  --key results/human_validation/proxy_key.csv \
  --output results/summary/human_validation_agreement.json
```

*(If the `jams` container was stopped or removed after a reboot, restart it first from `/home/nating/uni/6467/workg/JAMS`:)*

```bash
podman start jams
```

## Expected Output

`JAMS/results/summary/human_validation_agreement.json` will be written with:
- `n_annotated` (should be `100`)
- `agreement` (raw % agreement between human and 3-model proxy)
- `precision` and `recall` (proxy vs. human ground truth)
- `cohen_kappa` (inter-rater agreement $\kappa$)
- `confusion_matrix` (`tp`, `tn`, `fp`, `fn`)
