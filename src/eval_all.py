"""Re-evaluate every trained model of the L-CoM-Diff study from its SAVED weights (read-only use of ~/lung-nodule-ai-8001/backend;
nothing there is modified) and store per-nodule predictions, so that every table and figure can be regenerated from one file.

Sets
  lidc_dev : the 552 LIDC-IDRI nodules of the app's patient-level 80/20 split ("val" cache) = the set used for checkpoint
             selection during training -> reported as the DEVELOPMENT set, not as an independent test.
  nlst_ext : NLST lesion blocks (IDC expert annotations) of participants NOT in LUNA25, not pre-diagnostic, with a malignancy
             label (same cohort as the paper-1 primary analysis). Same preprocessing as the app (1 mm, 64^3, [-1000, 400] HU,
             built with the app's own dicom_utils by ~/paper_fm/nlst_prep.py). Never used for training or selection.
Outputs per nodule: malignancy score (regression head, 1-5), 3-class logits (if the classifier has that head), Dice vs the
LIDC consensus mask (LIDC only; NLST has no voxel masks here), L-CoM-Diff uncertainty summary.
usage: eval_all.py <model_type> [--sets lidc_dev,nlst_ext] [--mc 10 --steps 50] [--limit N]
       -> ~/paper_lcomdiff/results/pred_<model>_<set>.csv"""
import os, sys, argparse, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
B = "/home/smart/lung-nodule-ai-8001/backend"; sys.path.insert(0, B); os.chdir(B)  # weights/ and cache/ are relative paths there
OUT = "/home/smart/paper_lcomdiff/results"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")


def build(mt):
    import model_arch as M
    from monai.networks.nets import SwinUNETR
    if mt == "model_nodulenet":
        m = M.NoduleNet3D(); return m, m, "weights/nodulenet_detector_best.pth", "weights/nodulenet_classifier_best.pth"
    if mt == "model_deeplung": return M.FasterRCNN3D(), M.DPN3D(), "weights/deeplung_detector_best.pth", "weights/deeplung_classifier_best.pth"
    if mt == "model_sanet": return M.SANet3D(), M.SANetClassifier3D(), "weights/sanet_segmentation_best.pth", "weights/sanet_classifier_best.pth"
    if mt == "model_transunet": return M.TransUNet3DWrapper(in_channels=1, out_channels=1, img_size=64), M.NoduleClassifier3D(), "weights/transunet_segmentation_best.pth", "weights/transunet_classifier_best.pth"
    if mt == "model_emv_3d_cnn": return M.ResUNet3D(), M.EMV3DCNNClassifier(), "weights/segmentation_best.pth", "weights/emv_3d_cnn_best.pth"
    if mt == "model_swinunetr": return SwinUNETR(in_channels=1, out_channels=1, feature_size=24), M.SANetClassifier3D(), "weights/swinunetr_segmentation_best.pth", "weights/swinunetr_classifier_best.pth"
    if mt == "model_comdec": return SwinUNETR(in_channels=1, out_channels=1, feature_size=24), M.CoMDecClassifier3D(), "weights/comdec_segmentation_best.pth", "weights/comdec_classifier_best.pth"
    if mt in ("model_medsegdiff", "model_l_com_diff"):
        from med_seg_diff_wrapper import MedSegDiff3DWrapper
        clf = M.AUCoMClassifier3D() if mt == "model_l_com_diff" else M.CoMDecClassifier3D(); p = "lcomdiff" if mt == "model_l_com_diff" else "medsegdiff"
        return MedSegDiff3DWrapper(timesteps=100, dim=32, sampling_timesteps=12), clf, f"weights/{p}_segmentation_best.pth", f"weights/{p}_classifier_best.pth"
    return M.ResUNet3D(), M.NoduleClassifier3D(), "weights/segmentation_best.pth", "weights/classifier_best.pth"  # model_standard


def load_sets(names, limit):
    S = {}
    if "lidc_dev" in names:
        import pickle
        db = pickle.load(open(f"{B}/cache/nodules_db_val_split_0.2.pkl", "rb")); P, Mk, meta = [], [], []
        for n in db:
            f = f"{B}/cache/processed_patches/{n['annotation_id']}.npz"
            if not os.path.exists(f): continue
            z = np.load(f); P.append(z["patch"].astype(np.float32)); Mk.append(z["mask"].astype(np.float32))
            meta.append(dict(id=n["annotation_id"], PatientID=n["patient_id"], malignancy=n["malignancy"], diameter=n["diameter"], n_readers=len(n.get("annotation_ids", [1]))))
        S["lidc_dev"] = (np.stack(P), np.stack(Mk), pd.DataFrame(meta))
    if "nlst_ext" in names:
        M = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta.csv", dtype={"PatientID": str}); T = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta_time.csv")
        M = M.merge(T[["aid", "prediag"]], on="aid", how="left"); sel = (M.label.notna() & ~M.in_luna25 & ~M.prediag.fillna(False).astype(bool)).values
        X = np.load("/home/smart/paper_fm/feats/nlst_cnn.npy", mmap_mode="r"); idx = np.where(sel)[0]
        S["nlst_ext"] = (np.asarray(X[idx], np.float32), None, M.iloc[idx][["aid", "PatientID", "label", "diam_mm", "source"]].rename(columns={"aid": "id"}).reset_index(drop=True))
    if limit:
        S = {k: (v[0][:limit], None if v[1] is None else v[1][:limit], v[2].iloc[:limit]) for k, v in S.items()}
    return S


@torch.no_grad()
def run(mt, seg, clf, x, a):
    """x: (B,1,64,64,64) on GPU. Returns seg prob (B,1,64,64,64), score (B,), logits3 (B,3) or None, unc summary (B,) or None."""
    c = 32; s0 = (64 - c) // 2; crop = lambda t, sz=c, st=s0: t[:, :, st:st + sz, st:st + sz, st:st + sz]; unc = None
    if mt == "model_l_com_diff" or mt == "model_medsegdiff":
        with torch.amp.autocast("cuda", enabled=False):
            mc = torch.stack([seg.sample_3d(x.float(), batch_size=a.slice_bs, custom_sampling_timesteps=a.steps) for _ in range(a.mc)])
        pm = mc.mean(0)
        if mt == "model_l_com_diff":
            um = torch.abs(pm - 0.5) * 0.1                      # exactly as in the app's validation code (trainer.py)
            u_mean = um.mean().item(); sz = max(32, min(64, int(32 * (1.0 + 2.0 * min(u_mean, 0.5))))); st = (64 - sz) // 2
            out = clf(crop(x, sz, st), uncertainty_map=crop(um, sz, st)); unc = mc.std(0, unbiased=True).mean((1, 2, 3, 4))  # true MC SD, for analysis
        else:
            out = clf(crop(x))
        prob = pm
    elif mt == "model_nodulenet":
        _, _, lg = seg(x, mode="detector"); prob = torch.sigmoid(lg); out = clf(crop(x), mode="classifier")
    elif mt == "model_deeplung":
        cs, _ = seg(x); prob = torch.sigmoid(F.interpolate(cs[:, 1:2], size=x.shape[2:], mode="trilinear", align_corners=False))
        lg3 = clf(crop(x), return_3cls=True); o = clf(crop(x)); out = {"malignancy_3cls": lg3, "malignancy": o["malignancy"] if isinstance(o, dict) else o}
    else:
        prob = torch.sigmoid(seg(x)); out = clf(crop(x))
    score = out["malignancy"].float().view(-1); l3 = out.get("malignancy_3cls"); l3 = None if l3 is None else l3.float()
    return prob, score, l3, unc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--sets", default="lidc_dev,nlst_ext"); ap.add_argument("--mc", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--bs", type=int, default=4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--slice_bs", type=int, default=64)
    a = ap.parse_args(); torch.manual_seed(0)
    seg, clf, sp, cp = build(a.model); seg.load_state_dict(torch.load(sp, map_location="cpu", weights_only=True))
    if clf is not seg: clf.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
    seg, clf = seg.to(dev).eval(), clf.to(dev).eval()
    for name, (X, Mk, meta) in load_sets(a.sets.split(","), a.limit).items():
        t0 = time.time(); rows = []
        for i in range(0, len(X), a.bs):
            x = torch.from_numpy(X[i:i + a.bs])[:, None].to(dev); prob, score, l3, unc = run(a.model, seg, clf, x, a)
            for j in range(len(x)):
                r = dict(score=float(score[j]))
                if l3 is not None: r |= {f"p3_{k}": float(v) for k, v in enumerate(torch.softmax(l3[j], 0))}
                if unc is not None: r["mc_sd"] = float(unc[j])
                pb = (prob[j, 0] > 0.5).cpu().numpy(); r["pred_vox"] = int(pb.sum())
                if Mk is not None:
                    m = Mk[i + j] > 0.5; s = pb.sum() + m.sum(); r["dice"] = float(1.0 if s == 0 else 2 * (pb & m).sum() / s)
                rows.append(r)
            if i == 0: print(name, "first batch", round(time.time() - t0, 1), "s", flush=True)
        D = pd.concat([meta.reset_index(drop=True), pd.DataFrame(rows)], axis=1); f = f"{OUT}/pred_{a.model}{a.tag}_{name}.csv"; D.to_csv(f, index=False)
        print(name, len(D), "nodules", round((time.time() - t0) / 60, 1), "min ->", f, flush=True)


if __name__ == "__main__":
    main()
