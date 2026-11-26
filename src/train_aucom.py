"""Corrected AU-CoM classifier of L-CoM-Diff (user-approved fix, 24/11/2026). The diffusion segmentation model is unchanged/frozen.

Four defects of the original classifier training (lung-nodule-ai-8001/backend/trainer.py) are fixed:
  1. target: was focal-BCE on "rating >= 3.0" (all rating-3 nodules taught as malignant) while evaluation is 3-class
     (<2.5 / 2.5-3.5 / >=3.5)  ->  now the SAME objective as the CoM-Dec baseline: weighted 3-class CE [1.0, 0.8, 1.8]
     + 0.5 x normalised-BCE regression of the mean rating.
  2. "uncertainty" was |p - 0.5| x 0.1 (a near-constant CONFIDENCE map)  ->  now the true voxel-wise SD over the
     Monte-Carlo diffusion samples (mc_maps.py), scaled by its 95th percentile on the training set.
  3. train/test mismatch (1 sample x 15 steps at training, mean of 10 x 50 at test)  ->  identical MC protocol (5 x 12) for
     training, development and external sets.
  4. dynamic crop used the batch mean of the near-constant map (always ~35 voxels)  ->  per-nodule crop side
     32 + 16 x min(1, u_i / u95) where u_i = mean SD in the central 32^3 region; the crop is resampled to 32^3.
Variants (3 seeds each): "full" (true SD map + dynamic crop) and "no_unc" (zero map, fixed 32^3 crop = ablation).
Selection: lowest development (552-nodule val split) classification loss, exactly as the app selected every baseline.
Outputs: weights/aucom_<variant>_s<seed>.pt, results/pred_model_l_com_diff_fixed[_nounc]_s<seed>_{lidc_dev,nlst_ext}.csv
         results/train_aucom.json"""
import os, sys, json, pickle, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
B = "/home/smart/lung-nodule-ai-8001/backend"; sys.path.insert(0, B)
from model_arch import AUCoMClassifier3D
P = "/home/smart/paper_lcomdiff"; MC = "/media/smart/USB_SSD/lcom_mc"; os.makedirs(f"{P}/weights", exist_ok=True)
dev = "cuda"; H = 24  # half-size of the stored 48^3 region


class AUCoM3(AUCoMClassifier3D):
    """original AU-CoM architecture + a 3-class head on the same 64-d fused feature (like CoM-Dec)"""
    def __init__(self):
        super().__init__(); self.fc_3cls = nn.Linear(64, 3); self._feat = None
        self.fc_fusion.register_forward_hook(lambda m, i, o: setattr(self, "_feat", o))

    def forward(self, x, uncertainty_map=None):
        out = super().forward(x, uncertainty_map); out["malignancy_3cls"] = self.fc_3cls(self.dropout(F.relu(self._feat))); return out


def c48(v): return v[32 - H:32 + H, 32 - H:32 + H, 32 - H:32 + H]


def load_lidc():
    S = {}
    for split in ("train", "val"):
        db = pickle.load(open(f"{B}/cache/nodules_db_{split}_split_0.2.pkl", "rb")); X, U, meta = [], [], []
        for n in db:
            f = f"{B}/cache/processed_patches/{n['annotation_id']}.npz"
            if not os.path.exists(f): continue
            m = np.load(f"{MC}/lidc/{n['annotation_id']}.npz"); X.append(c48(np.load(f)["patch"]).astype(np.float32)); U.append(c48(m["sd"]).astype(np.float32))
            meta.append(dict(id=n["annotation_id"], PatientID=n["patient_id"], malignancy=n["malignancy"], diameter=n["diameter"]))
        S[split] = (np.stack(X), np.stack(U), pd.DataFrame(meta))
    return S


def load_nlst():
    M = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta.csv", dtype={"PatientID": str}); T = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta_time.csv")
    M = M.merge(T[["aid", "prediag"]], on="aid", how="left"); sel = ((M.label >= 0) & ~M.in_luna25 & ~M.prediag.fillna(False).astype(bool)).values
    X = np.load("/home/smart/paper_fm/feats/nlst_cnn.npy", mmap_mode="r"); idx = np.where(sel)[0]
    Xs = np.stack([c48(np.asarray(X[i], np.float32)) for i in idx]); Us = np.stack([c48(np.load(f"{MC}/nlst/{a}.npz")["sd"]).astype(np.float32) for a in M.aid.values[idx]])
    return Xs, Us, M.iloc[idx][["aid", "PatientID", "label", "diam_mm", "source"]].rename(columns={"aid": "id"}).reset_index(drop=True)


def crops(x, u, u95, use_unc):
    """x, u: (B, 48, 48, 48) tensors -> (B, 1, 32, 32, 32) CT and uncertainty inputs (per-nodule dynamic crop if use_unc)"""
    if not use_unc:
        s = H - 16; return x[:, None, s:s + 32, s:s + 32, s:s + 32], torch.zeros_like(x[:, None, :32, :32, :32])
    ui = u[:, H - 16:H + 16, H - 16:H + 16, H - 16:H + 16].mean((1, 2, 3)); sz = (32 + 16 * torch.clamp(ui / u95, max=1.0)).round().long()
    xo, uo = [], []
    for k in range(len(x)):
        h = int(sz[k]) // 2; sl = slice(H - h, H + h)
        xo.append(F.interpolate(x[k][None, None, sl, sl, sl], size=(32, 32, 32), mode="trilinear", align_corners=False))
        uo.append(F.interpolate(u[k][None, None, sl, sl, sl], size=(32, 32, 32), mode="trilinear", align_corners=False))
    return torch.cat(xo), torch.cat(uo) / u95


def aug(x, u):
    for ax in (1, 2, 3):
        if np.random.rand() > 0.5: x, u = x.flip(ax), u.flip(ax)
    k = np.random.randint(4); return torch.rot90(x, k, (2, 3)), torch.rot90(u, k, (2, 3))


def targets(r):
    r = torch.as_tensor(r, dtype=torch.float32, device=dev); t = torch.zeros(len(r), dtype=torch.long, device=dev); t[r >= 2.5] = 1; t[r >= 3.5] = 2; return r, t


W3 = torch.tensor([1.0, 0.8, 1.8], device=dev)


def loss_fn(out, r):
    r, t = targets(r); p = ((out["malignancy"].view(-1) - 1) / 4).clamp(1e-6, 1 - 1e-6); q = ((r - 1) / 4).clamp(0, 1)
    return F.cross_entropy(out["malignancy_3cls"], t, weight=W3) + 0.5 * F.binary_cross_entropy(p, q)


@torch.no_grad()
def predict(m, X, U, u95, use_unc, bs=64):
    m.eval(); R = []
    for i in range(0, len(X), bs):
        x, u = crops(torch.from_numpy(X[i:i + bs]).to(dev), torch.from_numpy(U[i:i + bs]).to(dev), u95, use_unc); o = m(x, uncertainty_map=u)
        R.append(np.c_[o["malignancy"].view(-1).cpu().numpy(), torch.softmax(o["malignancy_3cls"], 1).cpu().numpy()])
    return np.concatenate(R)


def run(S, NL, variant, seed, epochs=60, bs=16, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed); use_unc = variant == "full"
    Xt, Ut, Mt = S["train"]; Xv, Uv, Mv = S["val"]
    u95 = float(np.percentile(Ut[:, H - 16:H + 16, H - 16:H + 16, H - 16:H + 16].mean((1, 2, 3)), 95))
    m = AUCoM3().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, hist, rt, rv = 1e9, [], Mt.malignancy.values, Mv.malignancy.values; f = f"{P}/weights/aucom_{variant}_s{seed}.pt"
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(len(Xt)); tl = 0
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i + bs]; x, u = torch.from_numpy(Xt[b]).to(dev), torch.from_numpy(Ut[b]).to(dev); x, u = aug(x, u); x, u = crops(x, u, u95, use_unc)
            l = loss_fn(m(x, uncertainty_map=u), rt[b]); opt.zero_grad(); l.backward(); opt.step(); tl += l.item() * len(b)
        sch.step(); pv = predict(m, Xv, Uv, u95, use_unc); m.eval()
        with torch.no_grad():
            vl = float(loss_fn({"malignancy": torch.tensor(pv[:, 0], device=dev), "malignancy_3cls": torch.log(torch.tensor(pv[:, 1:], device=dev) + 1e-8)}, rv))
        hist.append((ep, tl / len(perm), vl))
        if vl < best: best = vl; torch.save(dict(state=m.state_dict(), u95=u95, epoch=ep, variant=variant), f)
    ck = torch.load(f); m.load_state_dict(ck["state"]); tag = "_fixed" if use_unc else "_fixed_nounc"; out = dict(best_epoch=ck["epoch"], best_val_loss=best, u95=u95)
    for name, (X, U, M) in dict(lidc_dev=(Xv, Uv, Mv), nlst_ext=NL).items():
        p = predict(m, X, U, u95, use_unc); D = M.copy(); D["score_reg"] = p[:, 0]; D[["p3_0", "p3_1", "p3_2"]] = p[:, 1:]; D["score"] = p[:, 1] + 3 * p[:, 2] + 5 * p[:, 3]
        D.to_csv(f"{P}/results/pred_model_l_com_diff{tag}_s{seed}_{name}.csv", index=False)
    print(variant, seed, out, flush=True); return out, hist


def main():
    t0 = time.time(); S = load_lidc(); NL = load_nlst(); print("data", {k: len(v[0]) for k, v in S.items()}, "nlst", len(NL[0]), round(time.time() - t0), "s", flush=True); R = {}
    for variant in ("full", "no_unc"):
        for seed in (0, 1, 2):
            R[f"{variant}_s{seed}"], _ = run(S, NL, variant, seed)
    json.dump(R, open(f"{P}/results/train_aucom.json", "w"), indent=1)


if __name__ == "__main__":
    main()
