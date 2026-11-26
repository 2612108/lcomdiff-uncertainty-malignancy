# Reference verification report (L-CoM-Diff, target: Machine Vision and Applications)

Date: 2026-11-26. Output: `refs.json` (45 entries, unique keys).

## How each entry was checked
- **Crossref REST API** (`api.crossref.org/works/<doi>`): 32 entries. Authors, title, venue, year, volume, and pages were copied by script from the live API response. Year = print year when Crossref has one (so nnU-Net = 2021, vol 18).
- **doi.org content negotiation** (DataCite CSL-JSON): 2 entries, the TCIA dataset DOIs for LIDC-IDRI (10.7937/K9/TCIA.2015.LO9QL9SX) and NLST (10.7937/TCIA.HMQ8-J677).
- **arXiv API**: 11 entries (DDPM, DDIM, Analog Bits, SegDiff, Wolleb, MedSegDiff, Kohl, Lakshminarayanan, Kendall & Gal, Gal & Ghahramani, Lundberg & Lee). Authors and titles come from arXiv. The venue comes from the arXiv comment field (ICLR 2021, ICLR'23, NIPS 2017, NeurIPS 2018, ICML 2016) or from the official proceedings page metadata:
  - PMLR v227 pp 1623–1639 (MedSegDiff, MIDL 2023; PMLR date 2024)
  - PMLR v172 pp 1336–1348 (Wolleb, MIDL 2022)
  - PMLR v48 pp 1050–1059 (Gal)
  - NeurIPS 2020 vol 33 pp 6840–6851 (DDPM)
  - NeurIPS/NIPS page ranges for Kohl, Lakshminarayanan, Kendall, and Lundberg were not checked, so the `pages` field is empty for them.
- **Machine Vision and Applications (journal 138):** 6 articles were found with the Crossref journal query (ISSN 0932-8092) and verified individually: mastouri2024mva, wu2023mva, martin2023mva, chen2024mva, fang2023mva, zhu2026mva.

## Caveats
- **SANet (mei2021sanet):** Crossref still holds only the early-access record (2021, no volume, pages "1-1"). Volume and pages are therefore left empty. The print issue (often cited as vol 44(8):4374–4387, 2022) could not be confirmed through Crossref. Check it on IEEE Xplore before final typesetting, or cite it as early access.
- **SegDiff (amit2021segdiff):** exists only as an arXiv preprint. It is kept because it was explicitly required. Remove it if the journal discourages preprints.
- **MedSegDiff:** MIDL 2023 paper, but PMLR gives the publication date as 2024. refs.json uses 2024.
- **Holm 1979 (Scand J Stat):** has no Crossref DOI (JSTOR DOI 10.2307/4615733 returns 404 at Crossref and doi.org). It was not included, following the "do not include unverifiable" rule. Efron & Tibshirani 1993 (bootstrap) and DeLong 1988 are included instead. If you use the Holm correction, add it manually without a DOI (Scand J Stat 6(2):65–70).
- **Dobrenkii et al.:** Crossref gives pages 1–6, not 1–7 as in the old manuscript.
- **MedSegDiff-V2:** pages are 6030–6038 (old manuscript: 6031–6039). Correct authors are Wu J, Ji W, Fu H, Xu M, Jin Y, Xu Y (the old list was wrong).

## Old references: errors found and decisions
| Old # | Problem found (Crossref) | Decision |
|---|---|---|
| 1 Armato | OK | kept |
| 2 Lee et al. SNEMI3D connectomics | Unrelated to 3D ResUNet | **dropped**; replaced by Çiçek 3D U-Net (MICCAI 2016) + He ResNet (CVPR 2016) |
| 3 DeepLung | OK | kept |
| 4 SANet | Crossref has no vol/pages (see above) | kept, early-access metadata |
| 5 Dobrenkii | pages 1–6 not 1–7 | kept, corrected |
| 6 NoduleNet | Wrong DOI (…32245-8_30 is a vestibular schwannoma paper). Wrong authors (correct: Tang H, Zhang C, Xie X) | kept with correct DOI 10.1007/978-3-030-32226-7_30 |
| 7 Shen MC-CNN | Author list incomplete | kept, authors from Crossref |
| 8 TransUNet arXiv | A published version exists | replaced by Chen et al., Med Image Anal 97:103280 (2024) |
| 9 Swin UNETR | OK | kept |
| 10 LungDxFormer (Sci Rep 2026) | Article number is 19233, not 12450. Authors incomplete/wrong | dropped (not needed for the MVA framing; can be restored with Crossref data if the text cites it) |
| 11 iW-Net, 12 Usman | Metadata OK | not carried over (seg-related-work slots now go to MVA and diffusion refs); can be restored if cited |
| 13 ShapeField-lung | DOI 10.1038/s41746-025-01420-x returns 404 (wrong DOI) | **dropped** |
| 14 Causey | Author list wrong (correct: Causey, Zhang, Ma, Jiang, Qualls, Politte, Prior, Zhang, Huang) | kept, corrected |
| 15 Liao | Pages wrong (correct: 41:1874–1884) | kept, corrected |
| 16 Yang DDGAN | DOI 10.1016/j.compbiomed.2022.105574 belongs to an unrelated SARS-CoV-2 paper | **dropped** |
| 17 Zhou npj Digit Med | OK, but off-topic (adenocarcinoma invasiveness) | dropped |
| 18 Kohl | OK (arXiv DOI). Venue NeurIPS 2018 | kept |
| 19 MedSegDiff-V2 | Authors and pages wrong | kept, corrected |
| 20 Diff-UNet | Authors incomplete. Vol 105 (not 99) | kept, corrected |
| 21 Urata IJCARS | Pages are 2295–2300 (not 415–423). Authors incomplete | dropped (synthesis, not segmentation/classification) |
| 22 MedSegLatDiff arXiv | Title mismatch per earlier review. Preprint only | dropped |
| 23 LCTfound TPAMI | DOI returns 404 at Crossref | **dropped** (unverifiable) |
| 24 TANGERINE | Authors wrong (real first author McConnell N). Article 83. Stray quote | dropped (foundation models no longer in scope) |
| 25–27 JIIM foundation-model papers | Did not support the sentence they were attached to (CXR/MRI). Ref 25 pages also differ (39:4015–4037) | dropped |

## Added (the earlier review flagged these as missing)
- **Diffusion and segmentation methods:** DDPM, DDIM, Analog Bits self-conditioning, SegDiff, Wolleb diffusion ensembles, MedSegDiff (MIDL)
- **Explainability:** SHAP
- **Uncertainty:** MC dropout, deep ensembles, Kendall & Gal
- **Clinical size-based management and Lung-RADS:** Fleischner 2017, Lung-RADS in NLST (Pinsky 2015), Brock/McWilliams 2013
- **Datasets and data processing:** NLST NEJM 2011 + TCIA dataset DOIs, pylidc/Hancock 2016
- **Related prior work:** Ardila 2019, Wu ISBI 2018 joint multi-task
- **Statistics:** DeLong, Efron bootstrap
- **Reporting checklists:** CLAIM 2020 + 2024
- **Segmentation reference:** nnU-Net
- **Target-journal citations:** 6 MVA articles

## Note on the count
45 entries is at the upper bound. If MVA or the text needs fewer, the easiest removals are tejani2024claim or mongan2020claim (keep one), efron1993, amit2021segdiff, and xing2025diffunet.
