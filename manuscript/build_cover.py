"""Cover letter for the MVA transfer (revised manuscript). Numbers from results/v2_stats.json."""
import json
from docx import Document
from docx.shared import Pt, Cm
S = json.load(open("/home/smart/paper_lcomdiff/results/v2_stats.json"))
N = {r["model"]: r for r in S["nlst"]}; L = {r["model"]: r for r in S["lidc"]}
md = json.load(open("/home/smart/paper_lcomdiff/results/v2b_stats.json"))["overall"]["Mask diameter"]
p, nu, size = N["L-CoM-Diff (proposed)"], N["L-CoM-Diff without uncertainty map"], N["Size only (annotation diameter)"]
TITLE = "Does diffusion sampling uncertainty help lung nodule malignancy classification? The L-CoM-Diff pipeline with external validation on screening CT"
d = Document(); st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
for s in d.sections: s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.5)
for t in [
    "Dear Editor-in-Chief,",
    f"We submit the manuscript “{TITLE}” to Machine Vision and Applications as a new submission.",
    "For transparency: an earlier version of this work, transferred from Signal, Image and Video Processing (Submission ID a96fbd3a-bea3-4186-8723-80973016c083), was declined by the journal on 11 December 2026 because its technical contribution was below the bar. That decision concerned the earlier version. The present manuscript is a substantially different study, as described below.",
    "Before resubmitting, we re-checked every result of the earlier version against the saved models and found serious problems: the held-out LIDC-IDRI set had been used for checkpoint selection and was wrongly called an independent test set; several confusion matrices and the FROC values had not been generated from model predictions; detection metrics were reported for a task with no detector; and the classifier was trained with an objective and an uncertainty map that did not match the evaluation. We therefore withdrew all earlier numbers and repeated the study:",
    "• every pipeline was re-evaluated from its saved weights and every table and figure is now produced by scripts from per-nodule predictions;",
    f"• we added an external test on {p['n']} nodules of {p['n_pt']} National Lung Screening Trial participants with cancer outcomes, never used for training or selection, with participant-level bootstrap confidence intervals and Holm-adjusted paired comparisons against nine re-trained reference pipelines and a size baseline measured identically for all lesions;",
    "• we corrected the classifier training protocol and isolated the diffusion uncertainty map with an ablation repeated over three seeds and a pre-set equivalence margin;",
    "• detection metrics, Lung-RADS, histopathology, and deployment claims were removed, and the references were verified.",
    f"The conclusions changed. L-CoM-Diff reaches a competitive external AUC ({p['auc']:.3f}), but the uncertainty map does not measurably help (difference {nu['d']:.3f}); nodule diameter measured identically for all lesions reaches {md['auc']:.3f}, as good as the networks; and the diffusion segmenter is less accurate and much slower than convolutional and transformer networks. We believe these negative and cautionary findings, obtained with a controlled ablation and an external test, are useful to the machine vision community working on diffusion models and uncertainty, and the title and abstract now state them plainly.",
    "The manuscript has not been published and is not under consideration elsewhere. Both authors approved the submission. The study used only public, de-identified data. The use of a large language model to assist with analysis code and text is declared in the Methods section.",
    "Thank you for considering our work.",
    "Sincerely,",
    "Thanh-Nghia Nguyen (corresponding author), on behalf of both authors\nFaculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam\nnghiant@hcmute.edu.vn"]:
    q = d.add_paragraph(t); q.paragraph_format.space_after = Pt(6)
d.save("/home/smart/paper_lcomdiff/manuscript/out/Cover_letter_MVA.docx"); print("ok")
