"""All tables of the revised L-CoM-Diff manuscript, computed only from results/pred_<model>_<set>.csv (eval_all.py).
LIDC development set (552 nodules, used for checkpoint selection -> optimistic):
  Dice (per nodule, vs 50 % consensus mask), 3-class accuracy / macro-F1 (classes from the mean reader rating: <2.5, 2.5-3.5, >=3.5;
  prediction = argmax of the 3-class head when the model has one, otherwise the regression score cut at 2.5 / 3.5, as in the app),
  malignant-class recall / precision / F1, AUC of the continuous score for rating >= 3.5 vs < 3.5.
NLST external set: AUC of the score for the pathology/clinical label, participant-level bootstrap 95 % CI (2000), paired
bootstrap difference vs L-CoM-Diff; size-only baseline (reader diameter in LIDC, annotation diameter in NLST).
-> results/stats.json, results/table_lidc.csv, results/table_nlst.csv, results/cm_<model>.csv"""
import glob, json, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix
R = "/home/smart/paper_lcomdiff/results"
NAMES = {"model_l_com_diff": "L-CoM-Diff", "model_standard": "3D ResUNet + 3D CNN", "model_emv_3d_cnn": "EMV-3D-CNN", "model_sanet": "SANet3D",
         "model_transunet": "TransUNet3D", "model_swinunetr": "Swin UNETR", "model_comdec": "CoM-Dec", "model_nodulenet": "NoduleNet3D",
         "model_deeplung": "DeepLung", "model_medsegdiff": "MedSegDiff"}


def cls3(r): return np.where(r < 2.5, 0, np.where(r < 3.5, 1, 2))


def app_score(D):
    """continuous score exactly as the app: models with a 3-class head -> P(B)*1 + P(I)*3 + P(M)*5; otherwise the regression head"""
    return (D.p3_0 + 3 * D.p3_1 + 5 * D.p3_2).values if "p3_0" in D else D.score.values


def app_class(D):
    return D[[f"p3_{k}" for k in range(3)]].values.argmax(1) if "p3_0" in D else cls3(D.score.values)


def boot(y, s, pid, ref=None, n=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(pid); ix = {p: np.where(pid == p)[0] for p in u}; A, D = [], []
    for _ in range(n):
        b = np.concatenate([ix[p] for p in rng.choice(u, len(u))])
        if len(np.unique(y[b])) < 2: continue
        A.append(roc_auc_score(y[b], s[b]))
        if ref is not None: D.append(A[-1] - roc_auc_score(y[b], ref[b]))
    o = dict(auc=float(roc_auc_score(y, s)), lo=float(np.percentile(A, 2.5)), hi=float(np.percentile(A, 97.5)))
    if ref is not None: D = np.array(D); o |= dict(d_vs_lcom=float(D.mean()), d_lo=float(np.percentile(D, 2.5)), d_hi=float(np.percentile(D, 97.5)), p=float(2 * min((D <= 0).mean(), (D >= 0).mean())))
    return o


def fixed_point(y, p, pid, ref=None, n=2000, seed=0):
    """binary malignant-vs-rest metrics at the app's own decision rule (no threshold tuned on the test set)"""
    from sklearn.metrics import balanced_accuracy_score as ba, precision_score as pr, recall_score as rc, accuracy_score as ac
    o = dict(acc=ac(y, p), bal_acc=ba(y, p), prec=pr(y, p, zero_division=0), rec=rc(y, p), f1=f1_score(y, p))
    if ref is not None:
        rng = np.random.default_rng(seed); u = np.unique(pid); ix = {q: np.where(pid == q)[0] for q in u}; d = []
        for _ in range(n):
            b = np.concatenate([ix[q] for q in rng.choice(u, len(u))]); d.append(f1_score(y[b], p[b]) - f1_score(y[b], ref[b]))
        d = np.array(d); o |= dict(f1_d_vs_lcom=float(np.mean(d)), f1_d_lo=float(np.percentile(d, 2.5)), f1_d_hi=float(np.percentile(d, 97.5)), f1_p=float(2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {k: float(v) for k, v in o.items()}


def main():
    out, TL, TN = {}, [], []
    files = {os.path.basename(f)[5:-4]: f for f in glob.glob(f"{R}/pred_model_*.csv") if "_test_" not in f and "_mc10x50" not in f and "_full" not in f}
    lref = pd.read_csv(files["model_l_com_diff_lidc_dev"]) if "model_l_com_diff_lidc_dev" in files else None
    nref = pd.read_csv(files["model_l_com_diff_nlst_ext"]).query("label >= 0").reset_index(drop=True) if "model_l_com_diff_nlst_ext" in files else None
    for m, name in NAMES.items():
        if f"{m}_lidc_dev" in files:
            D = pd.read_csv(files[f"{m}_lidc_dev"]); y3 = cls3(D.malignancy.values)
            p3 = app_class(D)
            cm = confusion_matrix(y3, p3, labels=[0, 1, 2]); pd.DataFrame(cm, index=["true_benign", "true_indet", "true_malig"], columns=["pred_benign", "pred_indet", "pred_malig"]).to_csv(f"{R}/cm_{m}.csv")
            tp = cm[2, 2]; rec = tp / cm[2].sum(); pre = tp / max(cm[:, 2].sum(), 1); yb = (D.malignancy.values >= 3.5).astype(int)
            a = boot(yb, app_score(D), D.PatientID.values, None if lref is None or m == "model_l_com_diff" else lref.score.values)
            TL.append(dict(model=name, n=len(D), dice=float(D.dice.mean()), dice_sd=float(D.dice.std()), acc3=float((p3 == y3).mean()), macro_f1=float(f1_score(y3, p3, average="macro")),
                           mal_rec=float(rec), mal_pre=float(pre), mal_f1=float(2 * rec * pre / max(rec + pre, 1e-9)), mal_pred_nonmal=int(cm[0, 2] + cm[1, 2]), **{f"auc_{k}": v for k, v in a.items()}))
        if f"{m}_nlst_ext" in files:
            D = pd.read_csv(files[f"{m}_nlst_ext"]); D = D[D.label >= 0].reset_index(drop=True); y = D.label.values.astype(int)  # -1 = no malignancy label
            TN.append(dict(model=name, n=len(D), n_pt=D.PatientID.nunique(), n_malig=int(y.sum()),
                           **boot(y, app_score(D), D.PatientID.astype(str).values, None if nref is None or m == "model_l_com_diff" else nref.score.values),
                           **fixed_point(y, (app_class(D) == 2).astype(int), D.PatientID.astype(str).values, None if nref is None or m == "model_l_com_diff" else (app_class(nref) == 2).astype(int))))
    if lref is not None:
        TL.append(dict(model="Size only (mean reader diameter)", n=len(lref), **{f"auc_{k}": v for k, v in boot((lref.malignancy.values >= 3.5).astype(int), lref.diameter.values, lref.PatientID.values, lref.score.values).items()}))
    if nref is not None:
        TN.append(dict(model="Size only (annotation diameter)", n=len(nref), **boot(nref.label.values.astype(int), nref.diam_mm.values, nref.PatientID.astype(str).values, nref.score.values)))
    pd.DataFrame(TL).to_csv(f"{R}/table_lidc.csv", index=False); pd.DataFrame(TN).to_csv(f"{R}/table_nlst.csv", index=False)
    json.dump(dict(lidc=TL, nlst=TN), open(f"{R}/stats.json", "w"), indent=1)
    pd.set_option("display.width", 250); print(pd.DataFrame(TL).round(3).to_string()); print(pd.DataFrame(TN).round(3).to_string())


if __name__ == "__main__":
    main()
