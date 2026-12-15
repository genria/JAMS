# JAMS Experimental Summary Report

## Overview

- Experiments aggregated: `exp1_main` (1,700 runs), `exp2_ablations` (160 runs), `exp3_time_budget` (160 runs) — **2,020 total raw runs**.
- All summary CSV/Markdown tables and figures were generated strictly from raw outputs.

## Exp 0: Asset Verification

- `mobilenetv2`: clean `val_pool` acc = `0.9420` (target >= `0.93`, passed=`True`)
- `resnet20`: clean `val_pool` acc = `0.9250` (target >= `0.91`, passed=`True`)
- `resnet56`: clean `val_pool` acc = `0.9440` (target >= `0.93`, passed=`True`)
- `vgg16_bn`: clean `val_pool` acc = `0.9425` (target >= `0.93`, passed=`True`)
- `vit_l16`: clean `val_pool` acc = `0.9875` (target >= `0.96`, passed=`True`)
- `vit_s16`: clean `val_pool` acc = `0.9860` (target >= `0.95`, passed=`True`)

## Exp 1 Highlights (B=2000)

| MUT | Best E_valid Selector | Best E_valid | JAMS (M8) E_valid | JAMS S_valid |
| --- | --- | --- | --- | --- |
| mobilenetv2 | M6 | 1389.8 | 813.6 | 147.3 |
| resnet56 | M6 | 1340.1 | 851.2 | 150.3 |
| vgg16_bn | M6 | 1344.3 | 848.8 | 147.4 |
| vit_l16 | M6 | 492.4 | 482.4 | 93.8 |
| vit_s16 | M6 | 923.6 | 660.4 | 103.0 |

## Exp 3 Highlights (Wall-Clock Time Budget)

- `resnet56`: JAMS (`M8`) completed `B=1020.0 ± 25.8` queries -> `E_valid=364.00 ± 34.19`, `S_valid=105.20 ± 5.85`, `F_valid=5.40 ± 1.26`.
- `vit_l16`: JAMS (`M8`) completed `B=1040.0 ± 21.1` queries -> `E_valid=205.50 ± 28.86`, `S_valid=66.30 ± 5.36`, `F_valid=5.70 ± 1.34`.

## Exp 5: Human Validation of Semantic Validity Proxy

- Main audit samples (`majority_vote`, `3` annotator(s)): `200` (`proxy_valid=100`, `proxy_invalid=100`)
- Inter-annotator agreement (main audit): Fleiss' kappa = `0.0456`, mean pairwise Cohen's kappa = `0.1929`, unanimous agreement = `0.6250`
- Primary ground-truth agreement (`majority_vote`): `0.5300`, Cohen's kappa = `0.0600`, PABAK = `0.0600`
- Proxy diagnostics: precision = `0.9700`, recall = `0.5160`, specificity = `0.7500`, FPR = `0.2500` (95% Wilson CI `[0.0889, 0.5323]`)
- Confusion matrix: `TP=97, TN=9, FP=3, FN=91`
- Beyond-cap sentinel controls (`n=20`): human-invalid rate = `0.8000`, proxy-invalid rate = `0.6500`, proxy false-acceptance rate = `0.1875` (95% Wilson CI `[0.0659, 0.4301]`)

## Generated Figures

- [budget_sweep_e_valid.png](figures/budget_sweep_e_valid.png)
- [budget_sweep_s_valid.png](figures/budget_sweep_s_valid.png)
- [budget_sweep_f_valid.png](figures/budget_sweep_f_valid.png)
- [severity_bands.png](figures/severity_bands.png)
- [ablations.png](figures/ablations.png)
- [time_budget.png](figures/time_budget.png)
- [hdbscan_sensitivity.png](figures/hdbscan_sensitivity.png)
