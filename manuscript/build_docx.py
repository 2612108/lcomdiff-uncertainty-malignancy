"""Build the MVA submission (Springer Nature, Word): out/Manuscript_LCoMDiff_MVA.docx with title page, abstract, body with
inline figures and tables, declarations, references. Every number comes from results/v2_stats.json or the result CSVs.
    ~/lung-nodule-ai-8001/backend/venv/bin/python build_docx.py"""
import os, re, json, pickle
import numpy as np, pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from omml import eq_paragraph, v as V, t as T, cat, sub, sup, frac, par, nary, func

H = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(H); RES = f"{P}/results"; OUT = f"{H}/out"; os.makedirs(OUT, exist_ok=True)
S = json.load(open(f"{RES}/v2_stats.json"))
BK = "/home/smart/lung-nodule-ai-8001/backend"

# ---------------- values ----------------
def L(name): return next(r for r in S["lidc"] if r["model"] == name)
def N(name): return next(r for r in S["nlst"] if r["model"] == name)
Lp, Lnu = L("L-CoM-Diff (proposed)"), L("L-CoM-Diff without uncertainty map")
Np, Nnu, Norig = N("L-CoM-Diff (proposed)"), N("L-CoM-Diff without uncertainty map"), N("L-CoM-Diff, original AU-CoM classifier")
Nsize = N("Size only (annotation diameter)"); N0 = Np; lc = S["lidc_counts"]
dbs = {s: pickle.load(open(f"{BK}/cache/nodules_db_{s}_split_0.2.pkl", "rb")) for s in ("train", "val")}
VAL = dict(lidc_train_n=len(dbs["train"]), lidc_train_pt=len({n["patient_id"] for n in dbs["train"]}), lidc_dev_n=len(dbs["val"]),
           lidc_dev_pt=len({n["patient_id"] for n in dbs["val"]}), lidc_total_n=len(dbs["train"]) + len(dbs["val"]),
           lcom_dice_5x12=float(pd.read_csv(f"{RES}/pred_model_l_com_diff_lidc_dev.csv").dice.mean()),
           sec_10x50=round(869.8 * 60 / 552), sec_5x12=round(166.2 * 60 / 552))
assert VAL["lidc_dev_n"] == Lp["n"] == lc["n"]
def v(k): return VAL[k]
def f3(x): return ("0.000" if abs(x) < 0.0005 else f"{x:.3f}").replace("-", "−")
def f2(x): return f"{x:.2f}".replace("-", "−")
def pc(x): return f"{100 * x:.1f}%"
def pf(p): return "p < 0.01" if p <= 0.01 else f"p = {p:.2f}"
def auc_ci(r, pre=""): return f"{f3(r[pre + 'auc'])} (95% CI {f3(r[pre + 'lo'])}–{f3(r[pre + 'hi'])})"
def dci(r): return f"95% CI {f3(r['d_lo'])} to {f3(r['d_hi'])}"
def st(k): return S["nlst_by_size"][k]
BASES = ["3D ResUNet + 3D CNN", "ResUNet + EMV-3D-CNN", "DeepLung", "NoduleNet", "SANet", "TransUNet", "Swin UNETR", "Swin UNETR + CoM-Dec", "MedSegDiff"]
sig = [N(b) for b in BASES if N(b)["p_holm"] <= 0.01 and N(b)["d"] < 0]
assert len(sig) == 8 and N("NoduleNet")["p_holm"] > 0.05
min_d_sig, max_d_sig = max(r["d"] for r in sig), min(r["d"] for r in sig)
lidc_aucs = [L(b)["auc_auc"] for b in BASES] + [Lnu["auc_auc"], L("L-CoM-Diff, original AU-CoM classifier")["auc_auc"]]
min_lidc_auc, max_lidc_auc = min(lidc_aucs), max(lidc_aucs)
assert all(L(b)["auc_p_holm"] > 0.05 for b in BASES)
seed_aucs = ", ".join(f3(x) for x in S["nlst_seed_auc"]["full"]); seed_aucs_nu = ", ".join(f3(x) for x in S["nlst_seed_auc"]["no_unc"])
strong = [N(b)["f1"] for b in ("NoduleNet", "Swin UNETR + CoM-Dec", "MedSegDiff", "3D ResUNet + 3D CNN")]
f1_range = f"{f3(min(strong))}–{f3(max(strong))}"
dice_top = [L(b)["dice_mean"] for b in ("3D ResUNet + 3D CNN", "NoduleNet", "SANet", "Swin UNETR", "Swin UNETR + CoM-Dec")]
dice_range = f"{f3(min(dice_top))}–{f3(max(dice_top))}"
# ---------------- v2b analyses (review response) ----------------
S2 = json.load(open(f"{RES}/v2b_stats.json")); T2 = S2["tost_nlst"]; AV = S2["added_value"]["overall"]; AVs = S2["added_value"]["lidc_subset"]
SUB = S2["lidc_subset"]; DS = S2["diam_by_source"]; SL = S2["seed_level_summary"]; ST = S2["strata_auto"]
assert T2["equivalent"]
_ld = pd.read_csv(f"{RES}/pred_model_swinunetr_lidc_dev.csv"); VAL["maskdiam_r"] = float(np.corrcoef(2 * (3 * _ld.pred_vox / 4 / np.pi) ** (1 / 3), _ld.diameter)[0, 1])
meds = [L(b)["dice_median"] for b in ("3D ResUNet + 3D CNN", "NoduleNet", "SANet", "TransUNet", "Swin UNETR", "Swin UNETR + CoM-Dec", "MedSegDiff")]
med_range = f"{f3(min(meds))}–{f3(max(meds))}"
def f1d(x): return f"{x:.1f}"
def lrp(r): return "p < 0.001" if r["lr_p"] < 0.001 else f"p = {r['lr_p']:.3f}"
DISP = {"DeepLung": "DeepLung-style", "NoduleNet": "NoduleNet-style", "SANet": "SANet-style"}
sig_all = [n for n, r in SL.items() if n != "NoduleNet-style" and r["max_p_holm"] <= 0.05 and r["min_d"] > 0]
_miss = [n for n in SL if n != "NoduleNet-style" and n not in sig_all]
seed_sentence = (f"Each of the three L-CoM-Diff seeds, taken alone, also exceeded {'all eight' if not _miss else ('seven' if len(_miss) == 1 else str(8 - len(_miss)))} of these pipelines"
                 + (f" (all except {', '.join(_miss)}, which was exceeded by the seed average but not by every single seed)" if _miss else "")
                 + f"; the smallest single-seed difference among them was {f3(min(SL[n]['min_d'] for n in sig_all))}.")
od = S2["overall"]["auto_minus_lcom"]
diam_vs_lcom = "higher than" if od["lo"] > 0 else ("lower than" if od["hi"] < 0 else "similar to")
diam_vs_lcom = f"{diam_vs_lcom} the AUC of L-CoM-Diff"
def _st(k):
    r = ST[k]; a = r["L-CoM-Diff_minus_diam"]
    return r, a
_s = []
for k, nm in (("<8", "below 8 mm"), ("8-<15", "from 8 to < 15 mm"), (">=15", "at 15 mm or more")):
    r, a = _st(k)
    if "L-CoM-Diff" not in r: continue
    rel = "higher than" if a["lo"] > 0 else ("lower than" if a["hi"] < 0 else "similar to")
    _s.append(f"{nm} ({r['n']} nodules, {r['n_malig']} malignant), the AUC of L-CoM-Diff was {f3(r['L-CoM-Diff']['auc'])}, {rel} that of the mask diameter ({f3(r['Mask diameter']['auc'])}; difference {f3(a['d'])}, 95% CI {f3(a['lo'])} to {f3(a['hi'])})")
strata_sentence = "Within mask-diameter strata (Table 3), " + "; ".join(_s) + "."
sr = SUB["rows"]; _cmp = []
for k in ("Mask diameter", "NoduleNet-style"):
    r = sr[k]; rel = "higher" if r["d_lo"] > 0 else ("lower" if r["d_hi"] < 0 else "not different")
    _cmp.append(f"{k[0].lower() + k[1:] if k != 'NoduleNet-style' else 'the NoduleNet-style pipeline'} was {rel} ({f3(r['d'])}, 95% CI {f3(r['d_lo'])} to {f3(r['d_hi'])})")
sub_sentence = "Compared with L-CoM-Diff, the " + _cmp[0] + ", and " + _cmp[1] + " (Table 4)."
_av = AV["L-CoM-Diff"]
disc_size = (f"Measured identically, size alone reached an AUC of {f3(S2['overall']['Mask diameter']['auc'])}, similar to L-CoM-Diff, and combining the two barely changed the cross-validated AUC, "
             f"although the likelihood-ratio test showed that the score carried some information beyond size. "
             f"The networks clearly exceeded size only for nodules of 8 to < 15 mm, where management is most uncertain.")
NS = dict(globals())

SRC = open(f"{H}/manuscript_src.md").read()
SRC = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1), NS)), SRC)

# ---------------- references ----------------
REF = {r["key"]: r for r in json.load(open(f"{H}/refs.json"))}
cache = json.load(open("/home/smart/paper_fm/manuscript/refs_cache.json"))  # CSL-JSON fetched from doi.org for paper 1 (verified)
def from_csl(k, venue=None):
    c = cache[k]; au = c.get("author", [])
    names = [f"{a.get('family', a.get('name', ''))} {''.join(x[0] for x in a.get('given', '').replace('-', ' ').split())}".strip() for a in au]
    a = ", ".join(names) if len(names) <= 6 else ", ".join(names[:3]) + ", et al"
    return dict(authors=a, title=re.sub(r"\s+", " ", c["title"]), venue=venue or (c.get("container-title") or ""), year=str(c["issued"]["date-parts"][0][0]),
                volume=c.get("volume", "") or "", pages=c.get("page", "") or "", doi=c["DOI"].lower() if "zenodo" not in c["DOI"].lower() else c["DOI"])
REF["idc"] = from_csl("idc", "Radiographics"); REF["sybil"] = from_csl("sybil", "J Clin Oncol")
REF["sybilds"] = from_csl("sybilds", "Zenodo [dataset]"); REF["nlstseg"] = from_csl("nlstseg", "Zenodo [dataset]"); REF["lidcnlst"] = from_csl("lidcnlst", "The Cancer Imaging Archive [dataset]")
REF["idc"]["pages"] = "e230180"; REF["lidcnlst"]["authors"] = REF["lidcnlst"]["authors"].replace("BAUDOT", "Baudot").replace("VOYTON", "Voyton").replace("CHIKBOUNI", "Chikbouni")
order = []
def cite(m):
    keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
    for k in keys:
        if k not in order: order.append(k)
    nums = sorted(order.index(k) + 1 for k in keys); out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1: j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(str(n) for n in nums[i:j + 1])); i = j + 1
    return "[" + ", ".join(out) + "]"
SRC = re.sub(r"\[(@[^\]]+)\]", cite, SRC)
missing = [k for k in order if k not in REF]; assert not missing, missing


def SEP(ti): return "" if ti.endswith("?") else "."


def fmt_ref(r):
    a = r["authors"].replace("et al.", "et al").rstrip("."); y = r["year"]; ti = r["title"].rstrip("."); ti = ti if ti.endswith("?") else ti; ven = r["venue"]; vol = r.get("volume", ""); pg = r.get("pages", "").replace("-", "–")
    doi = r.get("url") or (f"https://doi.org/{r['doi']}" if r.get("doi") else "")
    if "arXiv preprint" in ven: return f"{a} ({y}) {ti}{SEP(ti)} {ven.replace('arXiv preprint ', '')}. {doi}"
    if any(w in ven for w in ("Conference", "Proc ", "Proceedings", "MICCAI", "Brainlesion", "International Conference", "Workshop", "Symposium")) and not ven.startswith("Proc AAAI") and not ven.startswith("Proc Mach"):
        return f"{a} ({y}) {ti}{SEP(ti)} In: {ven}{', pp ' + pg if pg else ''}. {doi}"
    if ven.startswith("Proc Mach Learn Res") or ven.startswith("Adv Neural"):
        base = ven.split(" (")[0]; base = re.sub(r" \d+$", "", base)
        return f"{a} ({y}) {ti}{SEP(ti)} {base} {vol}{':' + pg if pg else ''}. {doi}"
    if "[dataset]" in ven or "Cancer Imaging Archive" in ven or "Springer US" in ven:
        return f"{a} ({y}) {ti}{SEP(ti)} {ven}. {doi}"
    return f"{a} ({y}) {ti}{SEP(ti)} {ven}{' ' + vol if vol else ''}{':' + pg if pg else ''}. {doi}"
REFS = [fmt_ref(REF[k]) for k in order]

# ---------------- equations ----------------
def bar(x): return f'<m:acc><m:accPr><m:chr m:val="&#772;"/></m:accPr><m:e>{x}</m:e></m:acc>'
def hat(x): return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{x}</m:e></m:acc>'
def tl(x): return f'<m:acc><m:accPr><m:chr m:val="&#771;"/></m:accPr><m:e>{x}</m:e></m:acc>'
def sqrt(x): return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{x}</m:e></m:rad>'
abt = sub(bar(V("α")), V("t")); pk = sup(V("p"), par(V("k"))); sumk = lambda b: nary("∑", cat(V("k"), T("=1")), V("K"), b)
EQ = {
    "forward": cat(sub(V("x"), V("t")), T(" = "), sqrt(abt), T(" "), sub(V("x"), T("0")), T(" + "), sqrt(cat(T("1 − "), abt)), T(" "), V("ε")),
    "diffloss": cat(sub(V("ℒ"), T("seg")), T(" = "), sub(T("𝔼"), cat(sub(V("x"), T("0")), T(","), V("ε"), T(","), V("t"))),
                    sup(par(cat(V("ε"), T(" − "), sub(V("ε"), V("θ")), par(cat(sub(V("x"), V("t")), T(", "), V("t"), T(", "), V("I"), T(", "), sub(hat(V("x")), T("0"))))), "‖", "‖"), T("2"))),
    "mean": cat(bar(V("p")), T(" = "), frac(T("1"), V("K")), sumk(pk)),
    "sd": cat(V("U"), T(" = "), sqrt(cat(frac(T("1"), cat(V("K"), T(" − 1"))), sumk(sup(par(cat(pk, T(" − "), bar(V("p")))), T("2")))))),
    "crop": cat(sub(V("ℓ"), V("i")), T(" = 32 + 16 "), func("min", par(cat(T("1, "), frac(sub(bar(V("u")), V("i")), sub(V("u"), T("95"))))))),
    "gate": cat(sup(V("F"), T("′")), T(" = "), V("F"), T(" ⊙ "), par(cat(T("1 + "), V("σ"), par(cat(V("g"), par(tl(V("U")))))))),
    "clfloss": cat(sub(V("ℒ"), T("clf")), T(" = − "), sub(V("w"), V("c")), T(" "), func("log", cat(T("softmax"), sub(par(V("z")), V("c")))),
                   T(" + 0.5 BCE"), par(cat(frac(cat(hat(V("r")), T(" − 1")), T("4")), T(", "), frac(cat(bar(V("r")), T(" − 1")), T("4"))))),
    "score": cat(V("s"), T(" = 1·"), sub(V("P"), T("B")), T(" + 3·"), sub(V("P"), T("I")), T(" + 5·"), sub(V("P"), T("M"))),
}

# ---------------- docx helpers ----------------
def new_doc():
    d = Document(); st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = st.paragraph_format; pf.line_spacing = 1.5; pf.space_after = Pt(4); pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for s in d.sections:
        s.top_margin = s.bottom_margin = s.left_margin = s.right_margin = Cm(2.5)
        p = s.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; r = p.add_run()
        for typ, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if typ: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ)
            else: e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
            r._r.append(e)
    z = d.settings.element.find(qn("w:zoom"))
    if z is not None and z.get(qn("w:percent")) is None: z.set(qn("w:percent"), "100")
    return d


def runs(p, text, size=None):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})", text):
        if not tok: continue
        if tok.startswith("**"): r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"): r = p.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("_{"): r = p.add_run(tok[2:-1]); r.font.subscript = True; r.italic = len(tok) <= 5 and tok[2:-1].isalpha()
        elif tok.startswith("^{"): r = p.add_run(tok[2:-1]); r.font.superscript = True
        else: r = p.add_run(tok)
        if size: r.font.size = Pt(size)
    return p


def para(d, text, size=None, align=None, single=False):
    p = d.add_paragraph(); runs(p, text, size)
    if align is not None: p.alignment = align
    if single: p.paragraph_format.line_spacing = 1.0
    return p


def heading(d, text, level):
    p = d.add_paragraph(); r = p.add_run(text); r.bold = True; r.font.size = Pt(12 if level == 1 else 11)
    if level == 2: r.italic = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8); p.paragraph_format.keep_with_next = True; p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def table(d, header, rows, widths, caption, foot, size=7.5):
    p = para(d, caption, size=10, single=True, align=WD_ALIGN_PARAGRAPH.LEFT); p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(8)
    t = d.add_table(rows=1 + len(rows), cols=len(header)); t.alignment = 1
    t.autofit = False
    for j, w in enumerate(widths): t.columns[j].width = Cm(w)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 567))); tw.set(qn("w:type"), "dxa")
    for old in t._tbl.tblPr.findall(qn("w:tblW")): t._tbl.tblPr.remove(old)
    t._tbl.tblPr.insert(1, tw)
    for i, row in enumerate([header] + rows):
        for j, x in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""; q = c.paragraphs[0]; q.paragraph_format.line_spacing = 1.0; q.paragraph_format.space_after = Pt(0)
            runs(q, str(x), size)
            if i == 0:
                for r in q.runs: r.bold = True
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
    pr = t._tbl.tblPr; b = OxmlElement("w:tblBorders")
    for e, val in (("top", "single"), ("left", "nil"), ("bottom", "single"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        el = OxmlElement(f"w:{e}"); el.set(qn("w:val"), val); el.set(qn("w:sz"), "6"); el.set(qn("w:color"), "000000"); b.append(el)
    for old in pr.findall(qn("w:tblBorders")): pr.remove(old)
    after = [x for x in (pr.find(qn(f"w:{n}")) for n in ("shd", "tblLayout", "tblCellMar", "tblLook")) if x is not None]
    after[0].addprevious(b) if after else pr.append(b)
    for c in t.rows[0].cells:
        tcPr = c._tc.get_or_add_tcPr(); bb = OxmlElement("w:tcBorders"); bt = OxmlElement("w:bottom")
        bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "4"); bt.set(qn("w:color"), "000000"); bb.append(bt); tcPr.append(bb)
    p = para(d, foot, size=8, single=True); p.paragraph_format.space_after = Pt(10)


def figure(d, n):
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(f"{H}/fig/Fig{n}.png", width=Cm({1: 16, 2: 16, 3: 16, 4: 12.5, 5: 16}[n]))
    para(d, CAPTIONS[n - 1], size=10, single=True, align=WD_ALIGN_PARAGRAPH.LEFT).paragraph_format.space_after = Pt(10)


CAPTIONS = [
    "**Fig. 1** Overview of L-CoM-Diff, illustrated with a development-set nodule. The diffusion segmenter samples every axial slice of the CT patch K times. The mean of the samples gives the foreground probability and the mask; their voxel-wise standard deviation gives the uncertainty map U. The AU-CoM classifier receives U and a CT crop whose side adapts to U, and predicts three rating tiers and a continuous malignancy score",
    "**Fig. 2** Architecture of the AU-CoM classifier. The CT crop and the uncertainty crop are each expanded to three channels by concentric re-cropping. The uncertainty path g produces a spatial gate a that modulates the feature map F of the VGG-type branch (Eq. 6), followed by squeeze-and-excitation (SE) channel attention. The features of the two branches are concatenated (C). BN, batch normalization; FC, fully connected layer; GAP, global average pooling",
    f"**Fig. 3** Segmentation on the LIDC-IDRI development set ({v('lidc_dev_n')} nodules). **a** Per-nodule Dice of the diffusion pipelines (L-CoM-Diff, K = 10, S = 50; MedSegDiff, K = 5, S = 12) and the convolutional and transformer segmenters; boxes show quartiles, whiskers extend to 1.5 times the interquartile range, dots are outliers, and diamonds are means. Pipelines sharing a segmenter (3D ResUNet with two classifiers) are shown once; the DeepLung-style backbone (mean {f3(L('DeepLung')['dice_mean'])}) is omitted for scale. **b** Mean Dice by mean reader diameter",
    "**Fig. 4** Development-set examples of L-CoM-Diff with the sampling budget used for the classifier (K = 5 samples, S = 12 steps): a large spiculated nodule, a nodule near the median Dice for 6–10 mm, and a small nodule with a low Dice. Rows give the mean reader diameter and the Dice of this K = 5, S = 12 mask. **a** Axial slice through the largest reference cross-section. **b** Reference consensus contour (blue) and predicted contour (orange). **c** Mean foreground probability over samples. **d** Sample standard deviation (uncertainty map U); the maximum of a Bernoulli standard deviation is 0.5",
    f"**Fig. 5** External test on NLST ({N0['n']} nodules, {N0['n_malig']} cancers). **a** Receiver operating characteristic curves, with the AUC in parentheses. The L-CoM-Diff curve uses the score averaged over three seeds, so its AUC can differ by 0.001 from the seed-averaged AUC in Table 2. Annotation diameter is measured differently for the two classes; mask diameter is measured identically for all lesions. **b** Paired difference in AUC from L-CoM-Diff with 95% participant-level bootstrap confidence intervals; filled orange circles, lower; blue squares, higher; open gray circles, not significantly different",
]


def build_tables():
    T = {}
    def lrow(name, label, dice=True):
        r = L(name)
        d_ = f3(r['dice_mean']) if dice and "dice_mean" in r else ("Same" if dice is None else "–")
        acc = f"{pc(r['acc3'])} ± {100 * r['acc3_sd']:.1f}" if "acc3_sd" in r else pc(r["acc3"])
        diff = f"{f3(r['auc_d'])}; {pf(r['auc_p_holm'])}" if "auc_d" in r else "Reference"
        return [label, d_, acc, pc(r["macro_f1"]), pc(r["mal_f1"]), f"{f3(r['auc_auc'])} ({f3(r['auc_lo'])}–{f3(r['auc_hi'])})", diff]
    rows = [lrow("L-CoM-Diff (proposed)", "L-CoM-Diff (proposed)"), lrow("L-CoM-Diff without uncertainty map", "  without uncertainty map", None),
            lrow("L-CoM-Diff, original AU-CoM classifier", "  prototype classifier", None)] + [lrow(b, DISP.get(b, b)) for b in BASES]
    sz = L("Size only (mean reader diameter)")
    rows.append(["Mean reader diameter", "–", "–", "–", "–", f"{f3(sz['auc_auc'])} ({f3(sz['auc_lo'])}–{f3(sz['auc_hi'])})", f"{f3(sz['auc_d'])}; {pf(sz['auc_p_holm'])}"])
    T[1] = (["Pipeline", "Dice", "Accuracy, 3 tiers", "Macro-F1", "F1, malig.", "AUC (95% CI)", "ΔAUC; p (Holm)"], rows,
            [3.9, 1.3, 2.0, 1.6, 1.5, 3.1, 2.6],
            f"**Table 1** Segmentation and classification on the LIDC-IDRI development set ({lc['n']} nodules, {lc['n_pt']} patients; {lc['benign']} benign-leaning, {lc['indet']} indeterminate, {lc['malig']} malignant-leaning)",
            f"This set was used for checkpoint selection of every pipeline, so all values are optimistic. L-CoM-Diff and its variants: mean (± SD for accuracy) over three classifier seeds; Dice of L-CoM-Diff with K = 10, S = 50 (with K = 5, S = 12: {f3(v('lcom_dice_5x12'))}); MedSegDiff with K = 5, S = 12. AUC for mean rating ≥ 3.5 versus < 3.5; ΔAUC, difference from L-CoM-Diff with Holm-adjusted bootstrap p. F1, malig., F1 of the malignant-leaning tier; AUC, area under the receiver operating characteristic curve; CI, confidence interval")
    def nrow(name, label):
        r = N(name); diff = f"{f3(r['d'])} ({f3(r['d_lo'])} to {f3(r['d_hi'])})" if "d" in r else "Reference"; p = pf(r["p_holm"]).replace("p = ", "").replace("p ", "") if "p_holm" in r else "–"
        if "sens" not in r: return [label, f"{f3(r['auc'])} ({f3(r['lo'])}–{f3(r['hi'])})", diff, p, "–", "–", "–", "–"]
        return [label, f"{f3(r['auc'])} ({f3(r['lo'])}–{f3(r['hi'])})", diff, p, pc(r["sens"]), pc(r["spec"]), pc(r["bal_acc"]), f3(r["f1"])]
    rows = [nrow("L-CoM-Diff (proposed)", "L-CoM-Diff (proposed)"), nrow("L-CoM-Diff without uncertainty map", "  without uncertainty map"),
            nrow("L-CoM-Diff, original AU-CoM classifier", "  prototype classifier")] + [nrow(b, DISP.get(b, b)) for b in BASES] + [nrow("Size only (annotation diameter)", "Annotation diameterᵃ")]
    md = S2["overall"]["Mask diameter"]; mo = S2["overall"]["auto_minus_lcom"]
    rows.append(["Mask diameter", f"{f3(md['auc'])} ({f3(md['lo'])}–{f3(md['hi'])})", f"{f3(mo['d'])} ({f3(mo['lo'])} to {f3(mo['hi'])})", pf(mo["p"]).replace("p = ", "").replace("p ", "") + "ᵇ", "–", "–", "–", "–"])
    T[2] = (["Pipeline", "AUC (95% CI)", "ΔAUC (95% CI)", "p (Holm)", "Sensi­tivity", "Speci­ficity", "Bal. acc.", "F1"], rows,
            [3.4, 2.9, 3.6, 1.2, 1.2, 1.2, 1.2, 1.0],
            f"**Table 2** External test on NLST ({N0['n']} nodules, {N0['n_malig']} malignant, {N0['n_pt']} participants); no retraining or recalibration",
            "ᵃ Measured differently for the two classes (Section 3.1); ᵇ unadjusted. Sensitivity, specificity, balanced accuracy (bal. acc.), and F1 when a nodule is called malignant if its predicted tier is malignant-leaning (no threshold tuned). L-CoM-Diff and its variants: mean over three classifier seeds. ΔAUC, paired difference from L-CoM-Diff (participant-level bootstrap, 2000 resamples); p values Holm-adjusted over the table. AUC, area under the receiver operating characteristic curve; CI, confidence interval")
    a = lambda r: f"{f3(r['auc'])} ({f3(r['lo'])}–{f3(r['hi'])})"; rows = []
    for k, nm in (("<8", "< 8 mm"), ("8-<15", "8 to < 15 mm"), (">=15", "≥ 15 mm")):
        r = ST[k]; dd = r["L-CoM-Diff_minus_diam"]
        rows.append([nm, f"{r['n']} ({r['n_malig']})", a(r["L-CoM-Diff"]), a(r["NoduleNet-style"]), a(r["Mask diameter"]), f"{f3(dd['d'])} ({f3(dd['lo'])} to {f3(dd['hi'])})"])
    T[3] = (["Mask diameter", "Nodules (malignant)", "L-CoM-Diff", "NoduleNet-style", "Mask diameter", "L-CoM-Diff minus diameter"], rows, [2.4, 2.2, 2.8, 2.8, 2.8, 3.2],
            "**Table 3** AUC (95% CI) on NLST within strata of the mask diameter",
            f"Mask diameter: volume-equivalent diameter of the mask predicted by the Swin UNETR pipeline, measured identically for all lesions. Overall, adding the L-CoM-Diff score to the logarithm of the mask diameter changed the cross-validated AUC from {f3(AV['diam_only'])} to {f3(AV['L-CoM-Diff']['auc'])} (likelihood-ratio {lrp(AV['L-CoM-Diff'])}). Confidence intervals from participant-level bootstrap. AUC, area under the receiver operating characteristic curve")
    rows = []; R4 = SUB["rows"]
    for k in ["L-CoM-Diff", "No uncertainty map"] + [DISP.get(b, b) if DISP.get(b, b) in R4 else b for b in BASES] + ["Mask diameter", "Annotation diameter"]:
        kk = k if k in R4 else DISP.get(k, k); r = R4[kk]
        rows.append([kk, a(r), f"{f3(r['d'])} ({f3(r['d_lo'])} to {f3(r['d_hi'])})" if "d" in r else "Reference", pf(r["p_holm"]).replace("p = ", "").replace("p ", "") if "p_holm" in r else "–"])
    T[4] = (["Pipeline or measure", "AUC (95% CI)", "ΔAUC (95% CI)", "p (Holm)"], rows, [4.6, 3.4, 4.2, 2.0],
            f"**Table 4** NLST subset annotated by LIDC-protocol readers only ({SUB['n']} nodules, {SUB['n_malig']} malignant, {SUB['n_pt']} participants)",
            "Benign and malignant nodules in this subset were marked by the same readers with the same method. ΔAUC, paired difference from L-CoM-Diff (participant-level bootstrap, 2000 resamples); p values Holm-adjusted over the table. AUC, area under the receiver operating characteristic curve; CI, confidence interval")
    return T


if __name__ == "__main__":
    blocks, cur = {}, None
    for line in SRC.splitlines():
        m = None if line.startswith("@EQ ") else re.match(r"@(TITLE|ABSTRACT|KEYWORDS)\s*(.*)", line)
        if m: cur = m.group(1); blocks[cur] = [m.group(2)] if m.group(2) else []; continue
        if line.startswith("# ") and cur != "BODY": cur = "BODY"; blocks[cur] = []
        blocks.setdefault(cur, []).append(line)
    TB = build_tables()
    d = new_doc()
    para(d, f"**{blocks['TITLE'][0]}**", size=14, align=WD_ALIGN_PARAGRAPH.CENTER)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Quang-Tuyen Lai"); r = p.add_run("1"); r.font.superscript = True; p.add_run(" · Thanh-Nghia Nguyen"); r = p.add_run("1*"); r.font.superscript = True
    para(d, "^{1} Faculty of Electrical and Electronics Engineering, Ho Chi Minh City University of Technology and Engineering (HCM-UTE), 1 Vo Van Ngan Street, Thu Duc, Ho Chi Minh City 700000, Vietnam", size=10, single=True)
    para(d, "^{*} Corresponding author: Thanh-Nghia Nguyen, nghiant@hcmute.edu.vn, ORCID 0000-0001-7366-2257", size=10, single=True)
    para(d, "Quang-Tuyen Lai: 2612108@student.hcmute.edu.vn, ORCID 0009-0003-9898-9696", size=10, single=True)
    heading(d, "Abstract", 1); abs_text = " ".join(l for l in blocks["ABSTRACT"] if l.strip()); para(d, abs_text)
    para(d, f"**Keywords** {blocks['KEYWORDS'][0].strip()}")
    body_words = 0; nfig = {"## 3.2 Diffusion segmenter": 1, "## 3.4 Reference pipelines": 2, "## 4.2 Classification on the development set": (3, 4), "## 4.4 Contribution of the uncertainty map": 5}
    ntab = {"## 4.3 External test on NLST": 1, "## 4.4 Contribution of the uncertainty map": 2, "## 4.6 Computational cost": 3, "# 5 Discussion": 4}
    for l in blocks["BODY"]:
        if l in ntab: table(d, *TB[ntab[l]][:3], *TB[ntab[l]][3:])
        if l in nfig:
            for n in (nfig[l] if isinstance(nfig[l], tuple) else (nfig[l],)): figure(d, n)
        if l.startswith("# "): heading(d, l[2:], 1)
        elif l.startswith("## "): heading(d, l[3:], 2)
        elif l.startswith("@EQ "): _, name, lab = l.split(); eq_paragraph(d, EQ[name], lab)
        elif l.startswith("- "):
            q = para(d, l[2:]); q.paragraph_format.left_indent = Cm(0.7); q.paragraph_format.first_line_indent = Cm(-0.4); q.runs[0].text = "• " + q.runs[0].text; body_words += len(l.split())
        elif l.strip():
            q = para(d, l); body_words += len(l.split())
            if l.startswith("where "): q.paragraph_format.first_line_indent = Cm(0)
    # ---------------- declarations ----------------
    heading(d, "Acknowledgements", 1)
    para(d, "We would like to thank the Ho Chi Minh City University of Technology and Engineering (HCM-UTE), Vietnam. The authors also thank the National Cancer Institute and the Foundation for the National Institutes of Health for the LIDC-IDRI and NLST data, and the teams who created the NLST-Sybil, NLSTSeg, and LIDC-annot-NLST501 annotations and the Imaging Data Commons.")
    heading(d, "Statements and Declarations", 1)
    for k, t_ in [("Funding", "The authors did not receive support from any organization for the submitted work."),
                  ("Competing interests", "The authors have no relevant financial or non-financial interests to disclose."),
                  ("Author contributions", "Quang-Tuyen Lai: conceptualization, methodology, software, investigation, formal analysis, data curation, visualization, writing – original draft. Thanh-Nghia Nguyen: conceptualization, supervision, validation, writing – review and editing. Both authors read and approved the final manuscript."),
                  ("Ethics approval and consent to participate", "This study used only public, de-identified data (LIDC-IDRI and NLST through The Cancer Imaging Archive and the Imaging Data Commons). NLST participants gave written informed consent at enrollment under protocols approved by the institutional review boards of the participating centers. No further approval was required."),
                  ("Data availability", "LIDC-IDRI is available from The Cancer Imaging Archive (https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX). NLST images are available through The Cancer Imaging Archive and the Imaging Data Commons (https://doi.org/10.7937/TCIA.HMQ8-J677), and the NLST-Sybil, NLSTSeg, and LIDC-annot-NLST501 annotations through the cited DOIs. The patient split, the list of external lesions, and the per-nodule predictions of all pipelines are available from the corresponding author on reasonable request."),
                  ("Code availability", "The training, evaluation, and statistics code is available from the corresponding author on reasonable request and will be released in a public repository on publication.")]:
        para(d, f"**{k}** {t_}")
    heading(d, "References", 1)
    for i, r_ in enumerate(REFS, 1):
        q = para(d, f"{i}. {r_}", size=10, single=True, align=WD_ALIGN_PARAGRAPH.LEFT); q.paragraph_format.left_indent = Cm(0.7); q.paragraph_format.first_line_indent = Cm(-0.7); q.paragraph_format.space_after = Pt(3)
    d.save(f"{OUT}/Manuscript_LCoMDiff_MVA.docx")
    json.dump(dict(order=order, refs=REFS), open(f"{OUT}/references_used.json", "w"), indent=1)
    unused = [k for k in REF if k not in order]
    print("abstract words", len(abs_text.split()), "| body words", body_words, "| refs", len(REFS), "| unused refs", unused)
