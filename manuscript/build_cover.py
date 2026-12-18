"""Cover letter for MVA (new submission, 18/12 advisor: no prior-version history). Numbers from results/v2_stats.json."""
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
    f"We submit the manuscript “{TITLE}” for consideration as an original article in Machine Vision and Applications.",
    "Diffusion segmenters can produce a sampling-uncertainty map at no extra labelling cost, and several recent pipelines feed such maps to a downstream classifier. Whether the map actually improves lesion classification has rarely been tested with a controlled ablation and an external test. We address this question for lung nodule malignancy on CT with the L-CoM-Diff pipeline:",
    "• every pipeline is evaluated from its saved weights, and every table and figure is produced by scripts from per-nodule predictions;",
    f"• an external test on {p['n']} nodules of {p['n_pt']} National Lung Screening Trial participants with cancer outcomes, never used for training or selection, with participant-level bootstrap confidence intervals and Holm-adjusted paired comparisons against nine re-trained reference pipelines and a size baseline measured identically for all lesions;",
    "• an ablation that isolates the diffusion uncertainty map, repeated over three seeds with a pre-set equivalence margin.",
    f"L-CoM-Diff reaches a competitive external AUC ({p['auc']:.3f}), but the uncertainty map does not measurably help (difference {nu['d']:.3f}); nodule diameter measured identically for all lesions reaches {md['auc']:.3f}, as good as the networks; and the diffusion segmenter is less accurate and much slower than convolutional and transformer networks. We believe these negative and cautionary findings, obtained with a controlled ablation and an external test, are useful to the machine vision community working on diffusion models and uncertainty, and the title and abstract state them plainly.",
    "The manuscript has not been published and is not under consideration elsewhere. Both authors approved the submission. The study used only public, de-identified data. The use of a large language model to assist with analysis code and text is declared in the Methods section.",
    "Thank you for considering our work.",
    "Sincerely,",
    "Thanh-Nghia Nguyen (corresponding author), on behalf of both authors\nFaculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam\nnghiant@hcmute.edu.vn"]:
    q = d.add_paragraph(t); q.paragraph_format.space_after = Pt(6)
d.save("/home/smart/paper_lcomdiff/manuscript/out/Cover_letter_MVA.docx"); print("ok")
