# Review: "L-CoM-Diff: Lung Co-Attention Multi-Task Diffusion with Uncertainty Guidance ..." (proposed for Machine Vision and Applications)

Page references are to the 28-page Editorial Manager PDF. Line numbers are the margin numbers. The blinded manuscript starts on PDF p.3.

## 1. Recommendation: Reject (resubmission possible only after a full re-analysis)

The confusion matrices in Fig. 12 contradict Table 2 for 8 of the 9 baselines. Two of those matrices put a baseline above the stated "runner-up," so the headline comparison cannot be trusted. The evaluation is a classification of nodules cropped at ground-truth centroids, yet it is reported with detection metrics (FROC, "detection sensitivity", false positives per scan). There is also no separate validation set: the test score appears as the "validation" curve in Fig. 9. These are problems of validity, not presentation. Major revision cannot fix them without new experiments.

## 2. Summary of claimed contributions

(i) A 2.5D self-conditioned diffusion segmenter with 12-step DDIM sampling and 5 Monte Carlo passes, whose voxel-wise sample SD ("Bessel-corrected") serves as a boundary-uncertainty map. (ii) AU-CoM, a VGG-3D + ResNet-3D classifier gated by this map, which predicts 3 classes from the LIDC mean malignancy rating (<2.5 / 2.5–3.5 / ≥3.5) plus attribute regression. (iii) Gradient SHAP heatmaps. (iv) A comparison with 9 models on 552 test nodules: ACC 89.67%, malignant F1 82.23%, Dice 65.24%, "11 false positives", plus TensorRT/PACS deployment claims.

## 3. Major concerns (ranked by severity)

**M1. Fig. 12 contradicts Table 2 (p.11–13).** I recomputed the metrics from the matrices printed in Fig. 12. Every row sums correctly to 191/256/105, as stated on p.10 l.43–44. The proposed model (176/238/81 → ACC 89.67, Rec 77.14, Pre 88.04, F1 82.23, FP 11) and 3D ResUNet match the table. The other baselines do not:

| Model | Fig. 12 (ACC / Rec / Pre / FP) | Table 2 (ACC / Rec / Pre / FP) |
|---|---|---|
| Swin UNETR | 67.93 / 74.29 / 65.00 / 42 | 65.40 / 66.67 / 72.16 / 27 |
| MedSegDiff-V2 | **71.74** / 76.19 / 68.38 / 37 | 66.85 / 72.38 / 66.67 / 38 |
| MC-CNN | **69.75** / 75.24 / 66.39 / 40 | 66.12 / 64.76 / 69.39 / 30 |
| NoduleNet3D | 67.03 / 72.38 / 69.72 / 33 | 62.50 / 73.33 / 65.25 / 41 |
| SANet3D | 64.86 / 72.38 / 63.33 / 44 | 63.04 / 73.33 / 61.60 / 48 |
| TransUNet | 63.22 / 68.57 / 62.61 / 43 | 66.12 / 70.48 / 63.79 / 42 |
| DeepLung | 59.24 / 69.52 / 61.86 / 45 | 57.61 / 68.57 / 64.86 / 39 |
| EMV-3D-CNN | 61.59 / 66.67 / 61.40 / 44 | 66.12 / 76.19 / 63.49 / 46 |

The panel titles repeat the Table 2 values, which the cell counts do not produce. By the figure, MedSegDiff-V2 and MC-CNN beat the "runner-up" 3D ResUNet (abstract l.25–27; p.13 l.48–49). Swin UNETR's "27 FP" (p.16 l.2) is 42 in its own matrix. Table 2 also gives 3D ResUNet and EMV-3D-CNN identical Dice (70.68) and detection sensitivity (99.28). *Fix:* release per-nodule predictions for every model and regenerate all tables and figures from them with one script. Explain how each discrepancy arose.

**M2. Detection metrics are applied to a classification task (p.11 l.40–43; p.12 l.9–12, Fig. 11; p.13 l.51–53).** Every input is a 64³ crop "centered on the nodule centroid" (p.5 l.13). No detector and no candidate generator is described. "Detection sensitivity 99.46%" and FROC therefore have no defined meaning. The "11 false positives" are simply the 3+8 non-malignant nodules predicted malignant (Fig. 12a), not detection FPs. There are also numerical conflicts:
- 11 FPs over 204 test scans is 0.054 FP/scan, yet Fig. 11 plots a full curve from 1/8 to 8 FP/scan.
- The text claims ">92.5% sensitivity at 0.125 and 0.25 FP/scan," but Fig. 11 shows about 0.845 and 0.89.
- Fig. 11 omits MC-CNN and EMV-3D-CNN.

*Fix:* remove FROC and detection sensitivity, or build and describe a real detection pipeline and score it with the LUNA16 protocol. Rename "false positives" to "non-malignant nodules called malignant." Report the full confusion matrix, per-class metrics, macro-AUC, and calibration (ECE).

**M3. No independent validation set: the test set was used for selection (p.10 l.40–56; Fig. 9).** Only a train/test split (2,099/552) is described. Fig. 9b reports "validation" accuracy of 89.67%, the same as the test accuracy, and p.10 l.55–56 says "independent test 3D Dice reaches its optimum of 65.24%." The ablation (Table 3) and the loss weights (Eq. 15, 17: "empirical") were also tuned and reported on the same 552 nodules. *Fix:* hold out a patient-level validation set and select checkpoints and hyperparameters on it only. Report the test set once. Run ≥3 seeds or patient-grouped 5-fold CV, and report mean ± SD.

**M4. The cohort definition does not add up (p.10 l.31–46).**
- LIDC-IDRI has 1,018 scans from 1,010 patients. "814 + 204 = 1,018 patients" therefore equals the scan count, which suggests the split was by scan, not by patient.
- It would also mean every scan contributed a nodule, but some LIDC scans contain no nodule ≥3 mm.
- "2,651 nodules" agreed by ≥2 of 4 readers is close to the ~2,669 lesions marked by *at least one* reader (Armato 2011). Requiring ≥2 readers should give far fewer.
- The text says "four radiologists," but nodules with only two marks are included. How was the mean computed, and how was the mask built ("union and thresholding at radiologist overlap" is self-contradictory)?

*Fix:* provide a STARD/CLAIM-style flow diagram, the clustering tool (e.g., pylidc settings), split IDs, the per-split class distribution, and the handling of nodules with <4 ratings.

**M5. The labels are radiologist suspicion ratings, not Lung-RADS or pathology.** The paper calls the classes "Lung-RADS-aligned" (p.8 l.20–22) and labels figures "Lung-RADS 4B/4X" (Fig. 2, 8, 13). Lung-RADS depends on size, attenuation, and growth, so these labels are not Lung-RADS categories. It also claims "authentic histopathologic hallmarks" (p.15 l.13–15), "detailed histopathologic analysis" (p.16 l.37), and "mitigating unnecessary invasive biopsies" (abstract). LIDC has no histopathology for these nodules. The FP etiologies ("prior infections", "granuloma", p.16 l.8–11) cannot be known without clinical history. *Fix:* call the classes "LIDC mean-rating tiers" and remove all Lung-RADS, histology, and biopsy claims.

**M6. Baselines are under-specified and missing the obvious ones.**
- Detectors (DeepLung, NoduleNet, SANet) and segmenters (TransUNet, Swin UNETR) do not output 3-class labels. How were classification heads added? Were they trained with the same crops, epochs, loss weights, and tuning budget? Nothing on this is reported.
- MedSegDiff-V2's Dice of 46.31 suggests it was under-tuned.
- The "3D ResUNet" is cited to a connectomics paper ([2]). EMV-3D-CNN [5] is an FP-reduction model, and MC-CNN [7] is labeled "Co-Seg"/"CoM-Dec."
- There is no nodule-diameter/volume baseline, which is a strong predictor of LIDC ratings, and no LIDC malignancy classifiers ([14], [15], [16] are cited but not run).

*Fix:* give a baseline protocol table. Add a size-only logistic model and at least two LIDC malignancy classifiers. Report results within size strata.

**M7. The ablation cannot isolate the claimed mechanism (Table 3, p.14).** Configs 1–3 are ResUNet variants, while 4–5 replace the whole architecture. Comparing "5 vs 3" therefore mixes backbone, multi-task head, crops, and uncertainty. *Fix:* within AU-CoM, run versions with A_unc = 0, with U(x) replaced by a random/constant map or by MC-dropout U(x), single-branch variants, and no attribute head. Report differences with patient-level bootstrap CIs.

**M8. Statistics (p.13 l.55–57).** Only "t = 8.94" is reported, and it is unclear what was paired. The Wilcoxon and McNemar statistics are missing. Accuracy on a single split is not a t-test setting. There is no CI and no multiplicity correction. The conclusion's "p < 0.0001 vs. baseline CNNs and ViTs" (p.17) extends a test run only against ResUNet. *Fix:* use McNemar or patient-level bootstrap CIs for ΔACC, ΔF1, and ΔAUC against every baseline, with Holm correction.

**M9. The uncertainty and segmentation claims are not supported.**
- Proposed Dice (65.24) is below 6 baselines. Fig. 13 masks show no preserved spiculation.
- "Well-calibrated" uncertainty is never measured. LIDC's multi-reader masks allow GED, Hungarian-matched IoU, or correlation of U(x) with reader disagreement (Probabilistic U-Net [18], MedSegLatDiff [22]).
- An SD over 5 samples is not a contribution. Taking SD over diffusion samples has been done before (Wolleb et al., MIDL 2022).
- U(x) maps in Fig. 4/13 are near-perfect radial rings.
- "ID 218" looks like a large irregular mass in Fig. 2c but a small round nodule in Fig. 4, 6, 8, and 13.
- SHAP faithfulness is not tested, and "Algorithm 3" (p.10 l.5) does not exist.

*Fix:* quantify uncertainty against reader variability. Use the same nodule throughout, or correct the IDs. Add deletion/insertion tests for the SHAP maps.

**M10. Compute and deployment claims (p.15).** 64 slices × 12 steps × 5 passes is 3,840 U-Net evaluations per nodule. This is hard to reconcile with 64.2 GFLOPs and 0.26 s. The TensorRT INT8, DICOM SR/PACS, and "15 s per entire thoracic CT" claims have no methods and need a detector this paper does not have. The Limitations section (p.16 l.56–57) then lists TensorRT as future work. *Fix:* report how FLOPs and latency were measured, or delete these claims.

**M11. Novelty versus prior work.** Multi-task segmentation + attributes + malignancy on LIDC exists (e.g., Wu et al., ISBI 2018), and so do diffusion-sample uncertainty and uncertainty-guided attention. The paper does not cite DDPM, DDIM, self-conditioning (Chen et al. 2022), SHAP/GradientSHAP, or Lung-RADS. Refs [25–27] (CXR/MRI foundation models in JIIM) do not support the sentence they are attached to.

## 4. Minor concerns

1. The build targets another journal: "Journal of Imaging Informatics in Medicine" appears in the header, cover letter, "Technical Imaging Informatics," and a copyright statement (p.1–2). Re-format for MVA (Springer Nature template).
2. Overclaims to remove: "state-of-the-art," "record low," "unprecedented," "breakthrough," "permanently prevent data leakage," "faithfully."
3. The abstract and p.13 give "+21.55%" and "+12.36%"; these are percentage points.
4. p.16 l.42: "correctly identify 88.04% of malignant nodules" is precision. Recall is 77.14%.
5. p.4 l.4–5: "indeterminate nodules account for over 45% of screening findings" has no citation. Lung-RADS 3 is far rarer.
6. p.7 l.40–41: a 32 mm crop cannot hold a 30 mm nodule with any margin, and the 50% crop (16 mm) truncates large nodules.
7. Template/LaTeX remnants: "epsilon_theta," "M_stack in [0, 1]^{64 x 64 x 64}," "G_sigma," "A_unc," "p_3cls," a broken glyph in Eq. 16, "the nodes are mapped" (p.10 l.45), and "3D ResUNet with adapted from" (p.3 l.47).
8. Data availability gives two alternatives ("will be made public ... (or: are available ... upon request)"). Commit to a public repository with code, weights, and split IDs. Add an AI-use statement and a CLAIM checklist.
9. References mix two styles ("1." vs "[25]"). Ref 24 has a stray quotation mark. Verify all 2025–2026 entries and DOIs (e.g., [10], [21]–[24]).
10. Figures: Fig. 12 panel text is unreadable at print size. Names are inconsistent ("CoM-Dec," "TransUNet3D"), and the Fig. 13 row labels overlap. Fig. 9c's caption is truncated in the figure file.
11. "Sub-3mm lesions" (Limitations) conflicts with "sub-4mm" (Sec. 3.7). LIDC nodules in this cohort are ≥3 mm.
12. Several sentences run over 30 words (e.g., the last sentence of the abstract, which is also garbled). Use US English consistently.

## 5. Checklist before external review

- [ ] Regenerate every number from saved per-nodule predictions and reconcile Table 2, Fig. 10, Fig. 11, Fig. 12, and the text.
- [ ] Add a patient-level validation set. Report the test set once, with multiple seeds or CV.
- [ ] Give a cohort flow diagram with a correct patient count, and release split IDs.
- [ ] Remove detection/FROC metrics, or add a real detector and score it with the LUNA16 protocol.
- [ ] Add baseline protocols, a size-only baseline, LIDC malignancy classifiers, and size-stratified results.
- [ ] Ablate AU-CoM internally (no gate, random U, single branch).
- [ ] Report bootstrap CIs, McNemar with Holm correction, AUC, and calibration.
- [ ] Validate uncertainty against multi-reader masks, and test SHAP faithfulness.
- [ ] Remove Lung-RADS, histopathology, biopsy, TensorRT/PACS, and superlative claims.
- [ ] Re-format for MVA. Add DDPM, DDIM, self-conditioning, and SHAP references. Add code, an AI-use statement, and a CLAIM checklist.
