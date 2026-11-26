"""Additional analyses requested by the mock review (v2b), CPU only, from results/pred_*.csv:
 1. NLST size baseline with ONE measurement method for every lesion: volume-equivalent diameter of the Swin UNETR mask
    (annotation diameters differ by source: Sybil = box size, others volume-equivalent).
 2. LIDC-annot-NLST501 subset (benign and malignant marked by the same readers with the same method).
 3. Diameter strata by automatic diameter with paired differences vs diameter.
 4. Added value over size: participant-grouped 5-fold CV logistic model log(diam) vs log(diam) + score; OOF AUC, bootstrap dAUC;
    likelihood-ratio test on all data.
 5. Seed-level robustness: paired bootstrap of every single L-CoM-Diff seed vs every reference pipeline (Holm within seed).
 6. Equivalence (TOST, margin +-0.02 AUC) for the uncertainty-map ablation: 90% bootstrap CI inside the margin.
-> results/v2b_stats.json"""
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import chi2
R = "/home/smart/paper_lcomdiff/results"
BASE = {"model_standard": "3D ResUNet + 3D CNN", "model_emv_3d_cnn": "ResUNet + EMV-3D-CNN", "model_deeplung": "DeepLung-style",
        "model_nodulenet": "NoduleNet-style", "model_sanet": "SANet-style", "model_transunet": "TransUNet", "model_swinunetr": "Swin UNETR",
        "model_comdec": "Swin UNETR + CoM-Dec", "model_medsegdiff": "MedSegDiff"}
def sc(D): return (D.p3_0 + 3 * D.p3_1 + 5 * D.p3_2).values if "p3_0" in D else D.score.values
def rd(m):
    D = pd.read_csv(f"{R}/pred_{m}_nlst_ext.csv"); return D[D.label >= 0].set_index("id")
F = [rd(f"model_l_com_diff_fixed_s{k}") for k in range(3)]; ids = F[0].index
NU = [rd(f"model_l_com_diff_fixed_nounc_s{k}").loc[ids] for k in range(3)]
y = F[0].label.values.astype(int); pid = F[0].PatientID.astype(str).values; src = F[0].source.values; dann = F[0].diam_mm.values
dauto = (2 * (3 * rd("model_swinunetr").loc[ids].pred_vox.values / 4 / np.pi) ** (1 / 3)).astype(float)  # mask-based diameter, same method for all lesions
S = {"L-CoM-Diff": [sc(d) for d in F], "No uncertainty map": [sc(d) for d in NU]} | {n: [sc(rd(m).loc[ids])] for m, n in BASE.items()}
S["Mask diameter"] = [dauto]; S["Annotation diameter"] = [dann]
u = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in u}; rng = np.random.default_rng(0); BS = [np.concatenate([ix[p] for p in rng.choice(u, len(u))]) for _ in range(2000)]

def auc_set(sel, L): return float(np.mean([roc_auc_score(y[sel], s[sel]) for s in L]))
def comp(sel, A, B, alpha=0.05):
    """seed-mean AUC of A, B on subset sel; paired bootstrap difference A-B"""
    D = []
    for b in BS:
        b = b[sel[b]]
        if len(np.unique(y[b])) < 2: continue
        D.append(auc_set(b, A) - auc_set(b, B))
    D = np.array(D); a, bb = auc_set(np.where(sel)[0], A), auc_set(np.where(sel)[0], B)
    return dict(a=a, b=bb, d=a - bb, lo=float(np.percentile(D, 100 * alpha / 2)), hi=float(np.percentile(D, 100 - 100 * alpha / 2)),
                p=float(min(1, 2 * min((D <= 0).mean(), (D >= 0).mean()) + 1 / len(D))), D=D)
def ci_auc(sel, A):
    v = []
    for b in BS:
        b = b[sel[b]]
        if len(np.unique(y[b])) > 1: v.append(auc_set(b, A))
    return dict(auc=auc_set(np.where(sel)[0], A), lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)))
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.zeros(m); run = 0
    for r, j in enumerate(o): run = max(run, min(1, (m - r) * ps[j])); adj[j] = run
    return adj
out = {}; ALL = np.ones(len(y), bool)
# 1. size baselines overall
out["overall"] = {k: ci_auc(ALL, S[k]) for k in ("L-CoM-Diff", "Mask diameter", "Annotation diameter")}
c = comp(ALL, S["Mask diameter"], S["L-CoM-Diff"]); out["overall"]["auto_minus_lcom"] = {k: v for k, v in c.items() if k != "D"}
out["diam_by_source"] = {f"{s}|{l}": dict(n=int(((src == s) & (y == l)).sum()), ann_median=float(np.median(dann[(src == s) & (y == l)])), auto_median=float(np.median(dauto[(src == s) & (y == l)])))
                         for s in np.unique(src) for l in (0, 1) if ((src == s) & (y == l)).any()}
# 2. LIDC-protocol subset
sub = src == "lidc_annot_nlst501"; rows = {}
for k in S:
    r = ci_auc(sub, S[k])
    if k != "L-CoM-Diff": c = comp(sub, S[k], S["L-CoM-Diff"]); r |= dict(d=c["d"], d_lo=c["lo"], d_hi=c["hi"], p=c["p"])
    rows[k] = r
ks = [k for k in rows if "p" in rows[k]]; adj = holm(np.array([rows[k]["p"] for k in ks]))
for k, a in zip(ks, adj): rows[k]["p_holm"] = float(a)
out["lidc_subset"] = dict(n=int(sub.sum()), n_malig=int(y[sub].sum()), n_pt=int(len(np.unique(pid[sub]))), rows=rows)
# 3. strata by automatic diameter
strata = {"<8": dauto < 8, "8-<15": (dauto >= 8) & (dauto < 15), ">=15": dauto >= 15}; out["strata_auto"] = {}
for nm, sel in strata.items():
    r = dict(n=int(sel.sum()), n_malig=int(y[sel].sum()))
    for k in ("L-CoM-Diff", "NoduleNet-style", "Mask diameter"):
        if len(np.unique(y[sel])) > 1: r[k] = ci_auc(sel, S[k])
    for k in ("L-CoM-Diff", "NoduleNet-style"):
        c = comp(sel, S[k], S["Mask diameter"]); r[f"{k}_minus_diam"] = {q: v for q, v in c.items() if q != "D"}
    out["strata_auto"][nm] = r
# 4. added value over size (automatic diameter), grouped 5-fold CV
fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(1).permutation(u))}; fo = np.array([fold[p] for p in pid])
def cv(X, sel):
    o = np.zeros(len(y))
    for k in range(5):
        tr, te = sel & (fo != k), sel & (fo == k); m = LogisticRegression(C=1e6, max_iter=5000).fit(X[tr], y[tr]); o[te] = m.predict_proba(X[te])[:, 1]
    return o
def llr(X0, X1, sel):
    def ll(X):
        q = LogisticRegression(C=1e6, max_iter=5000).fit(X[sel], y[sel]).predict_proba(X[sel])[:, 1]
        return float(np.sum(np.log(np.clip(np.where(y[sel] == 1, q, 1 - q), 1e-12, 1))))
    st = 2 * (ll(X1) - ll(X0)); return float(st), float(chi2.sf(st, X1.shape[1] - X0.shape[1]))
ld = np.log1p(dauto)[:, None]; out["added_value"] = {}
for nm, sel in (("overall", ALL), ("lidc_subset", sub)):
    base = cv(ld, sel); r = dict(diam_only=float(roc_auc_score(y[sel], base[sel])))
    for k in ("L-CoM-Diff", "NoduleNet-style"):
        X = np.c_[ld, np.mean(S[k], 0)]; comb = cv(X, sel); D = []
        for b in BS:
            b = b[sel[b]]
            if len(np.unique(y[b])) > 1: D.append(roc_auc_score(y[b], comb[b]) - roc_auc_score(y[b], base[b]))
        stt, p = llr(ld, X, sel)
        r[k] = dict(auc=float(roc_auc_score(y[sel], comb[sel])), d=float(roc_auc_score(y[sel], comb[sel]) - r["diam_only"]), lo=float(np.percentile(D, 2.5)), hi=float(np.percentile(D, 97.5)), lr_chi2=stt, lr_p=p)
    out["added_value"][nm] = r
# 5. seed-level robustness vs reference pipelines
seed = {}
for k in range(3):
    ps, ds = [], {}
    for n in BASE.values():
        c = comp(ALL, [S["L-CoM-Diff"][k]], S[n]); ds[n] = dict(d=c["d"], lo=c["lo"], hi=c["hi"], p=c["p"]); ps.append(c["p"])
    for n, a in zip(BASE.values(), holm(np.array(ps))): ds[n]["p_holm"] = float(a)
    seed[f"s{k}"] = ds
out["seed_level"] = seed
out["seed_level_summary"] = {n: dict(min_d=min(seed[s][n]["d"] for s in seed), max_p_holm=max(seed[s][n]["p_holm"] for s in seed)) for n in BASE.values()}
# 6. TOST for the uncertainty map
c = comp(ALL, S["L-CoM-Diff"], S["No uncertainty map"], alpha=0.10); out["tost_nlst"] = dict(d=c["d"], ci90=[c["lo"], c["hi"]], margin=0.02, equivalent=bool(c["lo"] > -0.02 and c["hi"] < 0.02))
json.dump(out, open(f"{R}/v2b_stats.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ("seed_level",)}, indent=1, default=float)[:7000])
