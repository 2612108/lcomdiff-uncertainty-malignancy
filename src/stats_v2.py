"""Tables of the MVA manuscript (v2), computed only from results/pred_*.csv.
L-CoM-Diff = frozen diffusion segmenter (Dice from the 10 x 50 run, *_full_*) + corrected AU-CoM classifier (3 seeds, "fixed");
ablation = same classifier without the uncertainty map ("fixed_nounc"); "original" = the published AU-CoM classifier.
Seed handling: every metric is computed per seed and averaged; bootstrap resamples participants and averages over seeds inside
each replicate, so CIs include the seed spread only through the mean. Paired differences are vs L-CoM-Diff; Holm over baselines.
-> results/v2_stats.json, results/v2_table_*.csv"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, recall_score, precision_score
R = "/home/smart/paper_lcomdiff/results"
BASE = {"model_standard": "3D ResUNet + 3D CNN", "model_emv_3d_cnn": "ResUNet + EMV-3D-CNN", "model_deeplung": "DeepLung",
        "model_nodulenet": "NoduleNet", "model_sanet": "SANet", "model_transunet": "TransUNet", "model_swinunetr": "Swin UNETR",
        "model_comdec": "Swin UNETR + CoM-Dec", "model_medsegdiff": "MedSegDiff"}
SEEDS = (0, 1, 2)


def cls3(r): return np.where(r < 2.5, 0, np.where(r < 3.5, 1, 2))
def score(D): return (D.p3_0 + 3 * D.p3_1 + 5 * D.p3_2).values if "p3_0" in D else D.score.values
def pcls(D): return D[["p3_0", "p3_1", "p3_2"]].values.argmax(1) if "p3_0" in D else cls3(D.score.values)


def rd(m, s, key=None):
    D = pd.read_csv(f"{R}/pred_{m}_{s}.csv")
    if s == "nlst_ext": D = D[D.label >= 0]
    return D.set_index("id")


def lcom(s, var="fixed"): return [rd(f"model_l_com_diff_{var}_s{k}", s) for k in SEEDS]


def pid_ix(pid, rng, n):
    u = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in u}
    for _ in range(n): yield np.concatenate([ix[p] for p in rng.choice(u, len(u))])


def boot_auc(y, S, pid, ref=None, n=2000, seed=0):
    """S, ref: lists of score arrays (seeds) -> seed-mean AUC, CI, paired diff vs ref"""
    f = lambda b, L: np.mean([roc_auc_score(y[b], s[b]) for s in L]); A, D = [], []
    for b in pid_ix(pid, np.random.default_rng(seed), n):
        if len(np.unique(y[b])) < 2: continue
        A.append(f(b, S))
        if ref is not None: D.append(A[-1] - f(b, ref))
    al = np.arange(len(y)); o = dict(auc=f(al, S), lo=np.percentile(A, 2.5), hi=np.percentile(A, 97.5))
    if ref is not None: D = np.array(D); o |= dict(d=f(al, S) - f(al, ref), d_lo=np.percentile(D, 2.5), d_hi=np.percentile(D, 97.5), p=min(1, 2 * min((D <= 0).mean(), (D >= 0).mean()) + 1 / len(D)))
    return {k: float(v) for k, v in o.items()}


def boot_mean(x, pid, ref=None, n=2000, seed=0):
    A, D = [], []
    for b in pid_ix(pid, np.random.default_rng(seed), n):
        A.append(x[b].mean())
        if ref is not None: D.append(A[-1] - ref[b].mean())
    o = dict(mean=x.mean(), lo=np.percentile(A, 2.5), hi=np.percentile(A, 97.5))
    if ref is not None: D = np.array(D); o |= dict(d=x.mean() - ref.mean(), d_lo=np.percentile(D, 2.5), d_hi=np.percentile(D, 97.5), p=min(1, 2 * min((D <= 0).mean(), (D >= 0).mean()) + 1 / len(D)))
    return {k: float(v) for k, v in o.items()}


def holm(rows, key="p", out="p_holm"):
    idx = [i for i, r in enumerate(rows) if key in r]; ps = np.array([rows[i][key] for i in idx]); o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, j in enumerate(o): run = max(run, min(1, (m - r) * ps[j])); adj[j] = run
    for i, a in zip(idx, adj): rows[i][out] = float(a)


def cls_metrics(y3, p3, ybin_true=None):
    cm = confusion_matrix(y3, p3, labels=[0, 1, 2]); tp = cm[2, 2]; rec = tp / cm[2].sum(); pre = tp / max(cm[:, 2].sum(), 1)
    return dict(acc3=float((y3 == p3).mean()), macro_f1=float(f1_score(y3, p3, average="macro")), mal_rec=float(rec), mal_pre=float(pre),
                mal_f1=float(2 * rec * pre / max(rec + pre, 1e-9)), nonmal_called_mal=int(cm[0, 2] + cm[1, 2])), cm


def binm(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(sens=tp / (tp + fn), spec=tn / (tn + fp), bal_acc=(tp / (tp + fn) + tn / (tn + fp)) / 2, ppv=tp / max(tp + fp, 1), f1=f1_score(y, p))


def mean_dicts(L): return {k: float(np.mean([d[k] for d in L])) for k in L[0]} | {k + "_sd": float(np.std([d[k] for d in L], ddof=1)) for k in L[0]}


def main():
    out = {}
    # ---------------- LIDC development set ----------------
    LF = lcom("lidc_dev"); ids = LF[0].index; LN = [d.loc[ids] for d in lcom("lidc_dev", "fixed_nounc")]
    seg = rd("model_l_com_diff_full", "lidc_dev").loc[ids]; orig = rd("model_l_com_diff", "lidc_dev").loc[ids]
    y3 = cls3(LF[0].malignancy.values); yb = (LF[0].malignancy.values >= 3.5).astype(int); pid = LF[0].PatientID.astype(str).values
    refS = [score(d) for d in LF]; refDice = seg.dice.values; rows = []; cms = {}
    def row(name, Ds, dice, is_ref=False, cm_key=None):
        mets = []
        for D in Ds:
            m, cm = cls_metrics(y3, pcls(D)); mets.append(m)
        if cm_key: cms[cm_key] = sum(cls_metrics(y3, pcls(D))[1] for D in Ds).tolist()
        r = dict(model=name, n=len(ids)) | (mean_dicts(mets) if len(Ds) > 1 else mets[0])
        if dice is not None: r |= {f"dice_{k}": v for k, v in boot_mean(dice, pid, None if is_ref else refDice).items()} | dict(dice_sd=float(dice.std()), dice_median=float(np.median(dice)))
        r |= {f"auc_{k}": v for k, v in boot_auc(yb, [score(D) for D in Ds], pid, None if is_ref else refS).items()}
        rows.append(r)
    row("L-CoM-Diff (proposed)", LF, refDice, True, "l_com_diff")
    row("L-CoM-Diff without uncertainty map", LN, None)
    row("L-CoM-Diff, original AU-CoM classifier", [orig], None, cm_key="original")
    for m, name in BASE.items():
        D = rd(m, "lidc_dev").loc[ids]; row(name, [D], D.dice.values, cm_key=m)
    rows.append(dict(model="Size only (mean reader diameter)", n=len(ids), **{f"auc_{k}": v for k, v in boot_auc(yb, [LF[0].diameter.values], pid, refS).items()}))
    holm(rows, "auc_p", "auc_p_holm"); holm(rows, "dice_p", "dice_p_holm"); out["lidc"] = rows; out["lidc_cm"] = cms
    out["lidc_counts"] = dict(n=len(ids), n_pt=int(len(np.unique(pid))), benign=int((y3 == 0).sum()), indet=int((y3 == 1).sum()), malig=int((y3 == 2).sum()))
    # Dice by size
    dz = pd.cut(LF[0].diameter.values, [0, 6, 10, 20, 100], right=False)
    out["dice_by_size"] = {str(c): dict(n=int((dz == c).sum()), l_com_diff=float(refDice[dz == c].mean()),
                                        swinunetr=float(rd("model_swinunetr", "lidc_dev").loc[ids].dice.values[dz == c].mean()),
                                        resunet=float(rd("model_standard", "lidc_dev").loc[ids].dice.values[dz == c].mean())) for c in dz.categories}
    out["dice_lt_0_3"] = dict(l_com_diff=int((refDice < 0.3).sum()), swinunetr=int((rd("model_swinunetr", "lidc_dev").loc[ids].dice.values < 0.3).sum()))
    # ---------------- NLST external ----------------
    NF = lcom("nlst_ext"); ids = NF[0].index; NN = [d.loc[ids] for d in lcom("nlst_ext", "fixed_nounc")]; orig = rd("model_l_com_diff", "nlst_ext").loc[ids]
    y = NF[0].label.values.astype(int); pid = NF[0].PatientID.astype(str).values; diam = NF[0].diam_mm.values; refS = [score(d) for d in NF]; rows = []
    def nrow(name, Ds, is_ref=False):
        r = dict(model=name, n=len(ids), n_pt=int(len(np.unique(pid))), n_malig=int(y.sum()))
        r |= boot_auc(y, [score(D) for D in Ds], pid, None if is_ref else refS)
        r |= mean_dicts([binm(y, (pcls(D) == 2).astype(int)) for D in Ds]) if len(Ds) > 1 else {k: float(v) for k, v in binm(y, (pcls(Ds[0]) == 2).astype(int)).items()}
        rows.append(r)
    nrow("L-CoM-Diff (proposed)", NF, True); nrow("L-CoM-Diff without uncertainty map", NN); nrow("L-CoM-Diff, original AU-CoM classifier", [orig])
    for m, name in BASE.items(): nrow(name, [rd(m, "nlst_ext").loc[ids]])
    rows.append(dict(model="Size only (annotation diameter)", n=len(ids), **boot_auc(y, [diam], pid, refS)))
    holm(rows); out["nlst"] = rows
    # size-stratified AUC (proposed vs size) and seed-level AUCs
    sz = pd.cut(diam, [0, 8, 15, 100], right=False); st = {}
    for c in sz.categories:
        k = np.asarray(sz == c)
        if len(np.unique(y[k])) < 2: continue
        st[str(c)] = dict(n=int(k.sum()), n_malig=int(y[k].sum()), l_com_diff=boot_auc(y[k], [s[k] for s in refS], pid[k]), size=boot_auc(y[k], [diam[k]], pid[k]),
                          nodulenet=boot_auc(y[k], [score(rd("model_nodulenet", "nlst_ext").loc[ids])[k]], pid[k]))
    out["nlst_by_size"] = st
    out["nlst_seed_auc"] = dict(full=[float(roc_auc_score(y, s)) for s in refS], no_unc=[float(roc_auc_score(y, score(d))) for d in NN])
    from scipy.stats import spearmanr
    out["nlst_score_vs_diam_rho"] = float(spearmanr(np.mean(refS, 0), diam).correlation)
    out["nlst_counts"] = dict(n=len(ids), n_pt=int(len(np.unique(pid))), n_malig=int(y.sum()), sources=NF[0].source.value_counts().to_dict(), diam_median=float(np.median(diam)))
    json.dump(out, open(f"{R}/v2_stats.json", "w"), indent=1)
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(out["lidc"]).round(3).to_string()); print(pd.DataFrame(out["nlst"]).round(3).to_string())
    print(json.dumps({k: out[k] for k in ("dice_by_size", "dice_lt_0_3", "nlst_by_size", "nlst_seed_auc", "nlst_score_vs_diam_rho", "nlst_counts", "lidc_counts")}, indent=0, default=str)[:4000])


if __name__ == "__main__":
    main()
