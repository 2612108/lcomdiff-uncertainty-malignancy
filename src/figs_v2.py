"""Figures of the MVA manuscript (v2), only from results/ files, MC maps and the LIDC cache (read-only)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve, roc_auc_score
R = "/home/smart/paper_lcomdiff/results"; O = "/home/smart/paper_lcomdiff/manuscript/fig"; B = "/home/smart/lung-nodule-ai-8001/backend"
from matplotlib import font_manager as fm
import glob
for f_ in glob.glob("/home/smart/.local/lo/root/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf"): fm.fontManager.addfont(f_)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
OK = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7", "#999999"]
S = json.load(open(f"{R}/v2_stats.json"))
def sc(D): return (D.p3_0 + 3 * D.p3_1 + 5 * D.p3_2).values if "p3_0" in D else D.score.values
def rd(m, s):
    D = pd.read_csv(f"{R}/pred_{m}_{s}.csv"); D = D[D.label >= 0] if s == "nlst_ext" else D; return D.set_index("id")
def save(fig, n): fig.savefig(f"{O}/Fig{n}.png", dpi=600); fig.savefig(f"{O}/Fig{n}.pdf"); plt.close(fig)

# ---- Fig 2: qualitative examples (LIDC development set) ----
F = rd("model_l_com_diff_full", "lidc_dev"); F = F.assign(d=F.dice)
pick = [F[(F.diameter >= 15)].sort_values("d").index[int(0.5 * (F.diameter >= 15).sum())],
        F[(F.diameter.between(6, 10))].sort_values("d").index[int(0.5 * F.diameter.between(6, 10).sum())],
        F[(F.diameter < 6)].sort_values("d").index[int(0.1 * (F.diameter < 6).sum())]]
fig, ax = plt.subplots(3, 4, figsize=(6.3, 4.9), gridspec_kw=dict(wspace=0.06, hspace=0.06, left=0.09, right=0.9, top=0.92, bottom=0.02))
for r, i in enumerate(pick):
    z = np.load(f"{B}/cache/processed_patches/{i}.npz"); m = np.load(f"/media/smart/USB_SSD/lcom_mc/lidc/{i}.npz"); g = z["mask"] > 0.5
    k = int(np.argmax(g.sum((1, 2)))) if g.any() else 32; pm = m["pm"].astype(np.float32); sd = m["sd"].astype(np.float32)
    sl = slice(12, 52)
    ax[r, 0].imshow(z["patch"][k][sl, sl], cmap="gray", vmin=0, vmax=1); ax[r, 1].imshow(z["patch"][k][sl, sl], cmap="gray", vmin=0, vmax=1)
    ax[r, 1].contour(g[k][sl, sl], [0.5], colors=[OK[2]], linewidths=1.0); ax[r, 1].contour((pm[k] > 0.5)[sl, sl], [0.5], colors=[OK[4]], linewidths=1.0)
    ax[r, 2].imshow(pm[k][sl, sl], cmap="viridis", vmin=0, vmax=1); im = ax[r, 3].imshow(sd[k][sl, sl], cmap="magma", vmin=0, vmax=0.5)
    pb = pm > 0.5; dk = 2 * (pb & g).sum() / max(pb.sum() + g.sum(), 1)
    ax[r, 0].set_ylabel(f"{F.loc[i, 'diameter']:.1f} mm\nDice {dk:.2f}", fontsize=8)
    for a in ax[r]:
        a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
for c, t in enumerate(["(a) CT", "(b) Reference (blue)\nvs prediction (orange)", "(c) Mean foreground\nprobability", "(d) Sample SD (U)"]): ax[0, c].set_title(t, fontsize=8.5)
cax = fig.add_axes([0.915, 0.36, 0.014, 0.24]); fig.colorbar(im, cax=cax, label="SD"); cax.tick_params(labelsize=7); save(fig, 4)

# ---- Fig 3: Dice distribution by model and by size ----
M = [("model_l_com_diff_full", "L-CoM-Diff"), ("model_medsegdiff", "MedSegDiff"), ("model_transunet", "TransUNet"), ("model_standard", "3D ResUNet"),
     ("model_nodulenet", "NoduleNet-style"), ("model_sanet", "SANet-style"), ("model_comdec", "Swin+CoM-Dec"), ("model_swinunetr", "Swin UNETR")]
ids = F.index; fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
data = [rd(m, "lidc_dev").loc[ids].dice.values for m, _ in M]
bp = ax[0].boxplot(data, orientation="horizontal", widths=0.6, showfliers=True, flierprops=dict(marker=".", ms=2, alpha=0.4), patch_artist=True, medianprops=dict(color="black"))
for p, c in zip(bp["boxes"], [OK[4]] + [OK[7]] * 7): p.set_facecolor(c); p.set_alpha(0.6)
ax[0].scatter([d.mean() for d in data], range(1, len(M) + 1), marker="D", s=12, color="black", zorder=3, label="mean")
ax[0].set_yticks(range(1, len(M) + 1)); ax[0].set_yticklabels([n for _, n in M]); ax[0].set_xlabel("Dice per nodule (n = 552)"); ax[0].set_xlim(-0.02, 1.0); ax[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.12), fontsize=7)
ax[0].text(-0.28, 1.02, "(a)", transform=ax[0].transAxes, fontweight="bold")
bins = list(S["dice_by_size"].keys()); lab = ["<6", "6–10", "10–20", "≥20"]
for j, (key, name, c) in enumerate([("l_com_diff", "L-CoM-Diff", OK[4]), ("resunet", "3D ResUNet", OK[5]), ("swinunetr", "Swin UNETR", OK[3])]):
    ax[1].plot(range(4), [S["dice_by_size"][b][key] for b in bins], "-o", color=c, label=name, ms=4, lw=1.5)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels([f"{l}\n(n={S['dice_by_size'][b]['n']})" for l, b in zip(lab, bins)]); ax[1].set_xlabel("Mean reader diameter (mm)"); ax[1].set_ylabel("Mean Dice")
ax[1].legend(frameon=False, fontsize=7); ax[1].text(-0.25, 1.02, "(b)", transform=ax[1].transAxes, fontweight="bold"); fig.tight_layout(); save(fig, 3)

# ---- Fig 4: NLST ROC + forest of AUC differences ----
S2 = json.load(open(f"{R}/v2b_stats.json"))
DN = {"DeepLung": "DeepLung-style", "NoduleNet": "NoduleNet-style", "SANet": "SANet-style", "L-CoM-Diff, original AU-CoM classifier": "Prototype classifier",
      "L-CoM-Diff without uncertainty map": "No uncertainty map", "Size only (annotation diameter)": "Annotation diameter"}
NF = [rd(f"model_l_com_diff_fixed_s{k}", "nlst_ext") for k in range(3)]; ids = NF[0].index; y = NF[0].label.values.astype(int)
dauto = 2 * (3 * rd("model_swinunetr", "nlst_ext").loc[ids].pred_vox.values / 4 / np.pi) ** (1 / 3)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
curves = [("L-CoM-Diff", np.mean([sc(d) for d in NF], 0), OK[4], "-"), ("NoduleNet-style", sc(rd("model_nodulenet", "nlst_ext").loc[ids]), OK[5], "-"),
          ("Swin UNETR", sc(rd("model_swinunetr", "nlst_ext").loc[ids]), OK[3], "-"), ("MedSegDiff", sc(rd("model_medsegdiff", "nlst_ext").loc[ids]), OK[6], "-"),
          ("Prototype classifier", rd("model_l_com_diff", "nlst_ext").loc[ids].score.values, OK[7], "--"), ("Mask diameter", dauto, OK[0], ":"),
          ("Annotation diameter", NF[0].diam_mm.values, OK[1], ":")]
for n, s_, c, ls in curves:
    f, t, _ = roc_curve(y, s_); ax[0].plot(f, t, ls, color=c, lw=1.3, label=f"{n} ({roc_auc_score(y, s_):.3f})")
ax[0].plot([0, 1], [0, 1], color="#BBBBBB", lw=0.6); ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("Sensitivity"); ax[0].legend(frameon=False, fontsize=6.5, loc="lower right")
ax[0].text(-0.2, 1.02, "(a)", transform=ax[0].transAxes, fontweight="bold")
rows = [dict(r, model=DN.get(r["model"], r["model"])) for r in S["nlst"] if "d" in r]
a2 = S2["overall"]["auto_minus_lcom"]; rows.append(dict(model="Mask diameter", d=a2["d"], d_lo=a2["lo"], d_hi=a2["hi"]))
rows = rows[::-1]
for i, r in enumerate(rows):
    lowr, high = r["d_hi"] < 0, r["d_lo"] > 0
    c, mk, fc = (OK[4], "o", OK[4]) if lowr else ((OK[5], "s", OK[5]) if high else (OK[7], "o", "white"))
    ax[1].errorbar(r["d"], i, xerr=[[r["d"] - r["d_lo"]], [r["d_hi"] - r["d"]]], fmt=mk, color=c, mfc=fc, ms=4, capsize=2, lw=1)
ax[1].axvline(0, color="#888888", lw=0.7); ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r["model"] for r in rows], fontsize=7)
ax[1].set_xlabel("AUC difference from L-CoM-Diff (95% CI)"); ax[1].text(-0.55, 1.02, "(b)", transform=ax[1].transAxes, fontweight="bold"); fig.tight_layout(); save(fig, 5)
print("picked", pick)
