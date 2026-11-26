"""Pre-compute the diffusion segmentation Monte-Carlo maps of the (frozen, unchanged) L-CoM-Diff segmentation model for every
LIDC nodule of the app's train and val caches, so the AU-CoM classifier can be retrained with the TRUE uncertainty
(voxel-wise SD over MC samples) and see exactly the same kind of map at training and at test time.
Per nodule: pm = mean foreground probability, sd = MC standard deviation (float16, 64^3).  MC=5 x 12 DDIM steps (fixed;
the classifier scores were shown to be identical at 10 x 50).  Also used for NLST blocks (--set nlst).
usage: mc_maps.py [--set lidc|nlst] -> /media/smart/USB_SSD/lcom_mc/<set>/<id>.npz (resumable)"""
import os, sys, argparse, pickle, time, numpy as np, pandas as pd, torch
B = "/home/smart/lung-nodule-ai-8001/backend"; sys.path.insert(0, B); os.chdir(B)
from med_seg_diff_wrapper import MedSegDiff3DWrapper
ap = argparse.ArgumentParser(); ap.add_argument("--set", default="lidc"); ap.add_argument("--mc", type=int, default=5); ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--bs", type=int, default=4); ap.add_argument("--slice_bs", type=int, default=32); a = ap.parse_args()
O = f"/media/smart/USB_SSD/lcom_mc/{a.set}"; os.makedirs(O, exist_ok=True); torch.manual_seed(0)
seg = MedSegDiff3DWrapper(timesteps=100, dim=32, sampling_timesteps=12); seg.load_state_dict(torch.load("weights/lcomdiff_segmentation_best.pth", map_location="cpu", weights_only=True)); seg = seg.cuda().eval()
if a.set == "lidc":
    ids = [n["annotation_id"] for s in ("train", "val") for n in pickle.load(open(f"cache/nodules_db_{s}_split_0.2.pkl", "rb"))]
    ids = [i for i in ids if os.path.exists(f"cache/processed_patches/{i}.npz")]; get = lambda i: np.load(f"cache/processed_patches/{i}.npz")["patch"].astype(np.float32)
else:
    M = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta.csv", dtype={"PatientID": str}); X = np.load("/home/smart/paper_fm/feats/nlst_cnn.npy", mmap_mode="r")
    T = pd.read_csv("/home/smart/paper_fm/feats/nlst_meta_time.csv"); Mt = M.merge(T[["aid", "prediag"]], on="aid", how="left")
    sel = ((Mt.label >= 0) & ~Mt.in_luna25 & ~Mt.prediag.fillna(False).astype(bool)).values  # external cohort only (labelled)
    pos = {aid: k for k, aid in enumerate(M.aid.values)}; ids = list(M.aid.values[sel]); get = lambda i: np.asarray(X[pos[i]], np.float32)
todo = [i for i in ids if not os.path.exists(f"{O}/{i}.npz")]; print(len(ids), "nodules,", len(todo), "to do", flush=True); t0 = time.time()
with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
    for k in range(0, len(todo), a.bs):
        b = todo[k:k + a.bs]; x = torch.from_numpy(np.stack([get(i) for i in b]))[:, None].cuda()
        mc = torch.stack([seg.sample_3d(x, batch_size=a.slice_bs, custom_sampling_timesteps=a.steps) for _ in range(a.mc)])
        pm, sd = mc.mean(0)[:, 0].cpu().numpy(), mc.std(0, unbiased=True)[:, 0].cpu().numpy()
        for j, i in enumerate(b): np.savez(f"{O}/{i}.npz", pm=pm[j].astype(np.float16), sd=sd[j].astype(np.float16))
        if k % 100 == 0: print(k + len(b), "/", len(todo), round((time.time() - t0) / 60, 1), "min", flush=True)
print("DONE", round((time.time() - t0) / 60, 1), "min", flush=True)
