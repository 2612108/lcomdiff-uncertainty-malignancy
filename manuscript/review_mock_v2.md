# Mock review v2 (blind paper-reviewer agent, 26/11/2026) — MVA — Recommendation: MAJOR REVISION
M1 NLST reference/diameter class-dependent (malignant from NLST-Sybil/NLSTSeg, benign from LIDC-annot-NLST501; diameter methods differ) -> size baseline inflated; use one diameter method, single-source subset.
M2 L-CoM-Diff 3-seed mean vs single-run baselines; seed spread 0.011 vs smallest margin 0.021 -> seed-level tests / retrain baselines with seeds.
M3 Prototype (bug-fixed) comparison: NLST may have influenced design; remove 0.062 from abstract; timeline; one-factor ablation.
M4 Null claim: no equivalence test (TOST); ablation changes U and crop together; only gating route; coarse K=5 maps; Fig 2 wording (U not only at boundary) and K mismatch; correlate U with reader disagreement.
M5 Added value over size: need diameter+score models (LR test, dAUC), paired within-stratum tests; >=15 mm AUC is chance.
M6 Baselines not faithful (detector re-implementations; DeepLung Dice 0.386); add nnU-Net; rename "-style"; measured runtimes ("two-three orders" claim).
M7 Inconsistencies: 2.5D vs 2D slice-wise; "more than 0.03" Dice (0.019 at same budget); 0.052 vs 0.053; size baseline three names; Dice p/medians not in tables; Table 1 deltas from unrounded values; delete "fifteen times".
M8 Reproducibility: code/split IDs on request only.
Minor: blinding (if double-blind); AI-use must be in Methods; reference style; table footnote letters; Fig 4b colour-only; Fig 2 colorbar/panel size; Fig 3a hides outliers; British vs US spelling; long sentences (~40 > 30 words); calibration; self-conditioning not ablated; 15 mm boundary ambiguity.
