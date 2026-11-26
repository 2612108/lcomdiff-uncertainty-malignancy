"""Fig. 1 (pipeline overview with real images of one development nodule) and Fig. 2 (AU-CoM architecture) of the MVA manuscript.
Schematics are drawn on a fixed grid (equal units in x and y) so that boxes, images and orthogonal connectors align exactly."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle
import glob
for f in glob.glob("/home/smart/.local/lo/root/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42})
O = "/home/smart/paper_lcomdiff/manuscript/fig"; B = "/home/smart/lung-nodule-ai-8001/backend"
INK, LINE = "#222222", "#444444"
C = dict(inp="#FFFFFF", conv="#DCE9F6", pool="#ECECEC", res="#DDF0E1", att="#FCEBC8", fc="#F3DDEA", seg="#DCE9F6", out="#F7F7F7")


def canvas(w_in, h_in, upi):
    fig = plt.figure(figsize=(w_in, h_in)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w_in * upi); ax.set_ylim(0, h_in * upi); ax.set_aspect("equal"); ax.axis("off"); return fig, ax


def box(ax, x, y, w, h, text, fc, fs=6.2, bold_first=False, lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=LINE, lw=lw, zorder=2))
    lines = text.split("\n")
    if bold_first:
        n = len(lines); lh = fs * 1.25 / 72 * UPI
        for i, l in enumerate(lines):
            ax.text(x + w / 2, y + h / 2 + (n - 1) / 2 * lh - i * lh, l, ha="center", va="center", fontsize=fs + (0.6 if i == 0 else 0), fontweight="bold" if i == 0 else "normal", color=INK, zorder=3)
    else: ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3, linespacing=1.2)


def path(ax, pts, arrow=True, lw=0.9, color=LINE):
    xs, ys = zip(*pts); ax.plot(xs[:-1] if arrow and len(pts) > 2 else xs, ys[:-1] if arrow and len(pts) > 2 else ys, color=color, lw=lw, solid_capstyle="butt", zorder=1)
    if arrow: ax.annotate("", pts[-1], pts[-2], arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", lw=lw, color=color, shrinkA=0, shrinkB=0), zorder=1)


def image(ax, img, x, y, s, cmap, vmin, vmax, label=None, sub=None, contours=None):
    ax.imshow(img, extent=(x, x + s, y, y + s), cmap=cmap, vmin=vmin, vmax=vmax, zorder=2, interpolation="nearest")
    ax.add_patch(plt.Rectangle((x, y), s, s, fill=False, ec=LINE, lw=0.8, zorder=4))
    if contours:
        n = img.shape[0]; X = x + (np.arange(n) + 0.5) * s / n; Y = y + s - (np.arange(n) + 0.5) * s / n
        for m, col in contours: ax.contour(X, Y, m.astype(float), [0.5], colors=[col], linewidths=1.0, zorder=3)
    if label: ax.text(x + s / 2, y + s + 1.6, label, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=INK)
    if sub: ax.text(x + s / 2, y - 1.6, sub, ha="center", va="top", fontsize=5.8, color="#444444", linespacing=1.15)


# =============== Fig. 1: pipeline overview ===============
UPI = 20; fig, ax = canvas(7.2, 3.55, UPI)  # 144 x 71 units
nid = 725; z = np.load(f"{B}/cache/processed_patches/{nid}.npz"); m = np.load(f"/media/smart/USB_SSD/lcom_mc/lidc/{nid}.npz")
g = z["mask"] > 0.5; k = int(np.argmax(g.sum((1, 2)))); sl = slice(8, 56); ct = z["patch"][k][sl, sl]; pm = m["pm"].astype(np.float32)[k][sl, sl]; sd = m["sd"].astype(np.float32)[k][sl, sl]; gg = g[k][sl, sl]
S = 20; YC, YU, YL = 39, 55, 23  # centre lines: input row, upper output row, lower output row
image(ax, ct, 3, YC - S / 2, S, "gray", 0, 1, "CT patch", "64³ voxels, 1 mm\n[−1000, 400] HU")
box(ax, 33, YC - S / 2, 30, S, "Diffusion segmenter\nconditional DDPM\n2D U-Net, slice by slice\nself-conditioning", C["seg"], fs=6.2, bold_first=True)
ax.text(48, YC - S / 2 - 1.6, "K stochastic DDIM samples,\nS steps each", ha="center", va="top", fontsize=5.8, color="#444444", linespacing=1.15)
image(ax, pm, 76, YU - S / 2, S, "viridis", 0, 1, "Mean probability  p̄")
image(ax, sd, 76, YL - S / 2, S, "magma", 0, 0.5, None, "Uncertainty map  U\n(SD over the K samples)")
image(ax, ct, 108, YU - S / 2, S, "gray", 0, 1, "Segmentation", "p̄ > 0.5 (orange)\nreference (blue)", contours=[(gg, "#56B4E9"), (pm > 0.5, "#E69F00")])
box(ax, 105, YL - S / 2, 22, S, "AU-CoM classifier\nVGG-type branch,\ngated by U\n+ residual branch", C["fc"], fs=6.2, bold_first=True)
box(ax, 132.5, YL - S / 2, 10, S, "3 rating\ntiers\n+\nscore s", C["out"], fs=6.0)
path(ax, [(23, YC), (33, YC)])
path(ax, [(63, YC), (69.5, YC), (69.5, YU), (76, YU)]); path(ax, [(69.5, YC), (69.5, YL), (76, YL)])
ax.add_patch(Circle((69.5, YC), 0.55, fc=LINE, ec=LINE, zorder=3))
path(ax, [(96, YU), (108, YU)]); path(ax, [(96, YL), (105, YL)])
ax.text(100.5, YL + 1.2, "U", ha="center", va="bottom", fontsize=6.2, color=INK, fontstyle="italic")
path(ax, [(13, YC - S / 2 - 7.4), (13, 2.5), (116, 2.5), (116, YL - S / 2)])
ax.text(43, 3.5, "CT crop, side adapted to U (Eq. 5), resampled to 32³", ha="center", va="bottom", fontsize=5.8, color="#444444")
path(ax, [(127, YL), (132.5, YL)])
fig.savefig(f"{O}/Fig1.png", dpi=600); fig.savefig(f"{O}/Fig1.pdf"); plt.close(fig)

# =============== Fig. 2: AU-CoM architecture ===============
UPI = 25; fig, ax = canvas(7.2, 3.5, UPI)  # 180 x 87.5 units
W, H, GAP = 11.2, 13, 2.4; X0 = 33; col = lambda i: X0 + i * (W + GAP)
YT, YM, YB = 66, 37, 9   # top (uncertainty path), middle (VGG-type branch), bottom (residual branch)
def row(y, items, start=0):
    for i, (t, c) in enumerate(items):
        box(ax, col(start + i), y, W, H, t, C[c], fs=5.3)
        if i: path(ax, [(col(start + i - 1) + W, y + H / 2), (col(start + i), y + H / 2)])
vgg = [("Conv 3×3×3\n32 ch\nBN, ReLU", "conv"), ("Conv 3×3×3\n64 ch\nBN, ReLU", "conv"), ("Max pool\n2", "pool"), ("Residual\nblock\n128 ch", "res"),
       ("Gate\nF·(1 + a)\nEq. 6", "att"), ("Channel\nattention\n(SE)", "att"), ("Max pool\n2", "pool"), ("GAP\nFC 64\nReLU", "fc")]
res = [("Conv 5×5×5\n32 ch, s = 2\nBN, ReLU", "conv"), ("Residual\nblock\n64 ch", "res"), ("Max pool\n2", "pool"), ("Residual\nblock\n128 ch", "res"), ("Max pool\n2", "pool"), ("GAP\nFC 64\nReLU", "fc")]
row(YM, vgg); row(YB, res[:-1])
box(ax, col(7), YB, W, H, res[-1][0], C["fc"], fs=5.3); path(ax, [(col(4) + W, YB + H / 2), (col(7), YB + H / 2)])  # last box aligned with the VGG branch
# inputs
box(ax, 2, YT, W, H, "U crop\n32³", C["inp"], fs=5.8); box(ax, 2 + W + GAP, YT, W, H, "3 concentric\nscales\n100/75/50%", C["pool"], fs=5.4)
path(ax, [(2 + W, YT + H / 2), (2 + W + GAP, YT + H / 2)])
yc = (YM + YB + H) / 2 - H / 2
box(ax, 2, yc, W, H, "CT crop\n32³", C["inp"], fs=5.8); box(ax, 2 + W + GAP, yc, W, H, "3 concentric\nscales\n100/75/50%", C["pool"], fs=5.4)
path(ax, [(2 + W, yc + H / 2), (2 + W + GAP, yc + H / 2)])
xs = 2 + 2 * W + GAP; xm = (xs + X0) / 2
path(ax, [(xs, yc + H / 2), (xm, yc + H / 2), (xm, YM + H / 2), (X0, YM + H / 2)]); path(ax, [(xm, yc + H / 2), (xm, YB + H / 2), (X0, YB + H / 2)])
ax.add_patch(Circle((xm, yc + H / 2), 0.6, fc=LINE, ec=LINE, zorder=3))
# uncertainty path g
box(ax, col(1), YT, W, H, "Conv 3×3×3\n16 ch\nBN, ReLU", C["conv"], fs=5.3); box(ax, col(2), YT, W, H, "Conv 1×1×1\n1 ch\nsigmoid", C["conv"], fs=5.3)
path(ax, [(xs, YT + H / 2), (col(1), YT + H / 2)]); path(ax, [(col(1) + W, YT + H / 2), (col(2), YT + H / 2)])
gx = col(4) + W / 2; path(ax, [(col(2) + W, YT + H / 2), (gx, YT + H / 2), (gx, YM + H)])
ax.text(gx + 1.2, (YT + YM + H) / 2 + 2, "a = σ(g(Ũ))", ha="left", va="center", fontsize=5.8, color=INK, fontstyle="italic")
ax.text(col(1), YT + H + 1.6, "g, applied to U resized to the size of F", ha="left", va="bottom", fontsize=5.6, color="#444444")
# fusion and heads
xf = col(7) + W + 5; yf = (YM + YB + H) / 2
ax.add_patch(Circle((xf, yf), 2.2, fc="white", ec=LINE, lw=0.8, zorder=3)); ax.text(xf, yf, "C", ha="center", va="center", fontsize=6, color=INK, zorder=4)
path(ax, [(col(7) + W, YM + H / 2), (xf, YM + H / 2), (xf, yf + 2.2)]); path(ax, [(col(7) + W, YB + H / 2), (xf, YB + H / 2), (xf, yf - 2.2)])
xb = xf + 5.2; box(ax, xb, yf - H / 2, W, H, "FC 64\nReLU\ndropout 0.4", C["fc"], fs=5.3); path(ax, [(xf + 2.2, yf), (xb, yf)])
ax.text(xf - 3.2, yf, "concat", ha="right", va="center", fontsize=5.4, color="#444444")
hx, hw, hh = xb + W + 4.4, 180 - (xb + W + 4.4) - 1.2, 9.5; xk = xb + W + 2.2
box(ax, hx, yf + 1.5, hw, hh, "3 tiers\n(softmax)", C["out"], fs=5.3); box(ax, hx, yf - 1.5 - hh, hw, hh, "Rating r̂\n(regression)", C["out"], fs=5.3)
path(ax, [(xb + W, yf), (xk, yf), (xk, yf + 1.5 + hh / 2), (hx, yf + 1.5 + hh / 2)]); path(ax, [(xk, yf), (xk, yf - 1.5 - hh / 2), (hx, yf - 1.5 - hh / 2)])
ax.add_patch(Circle((xk, yf), 0.6, fc=LINE, ec=LINE, zorder=3))
ax.text(col(0), YM + H + 1.6, "VGG-type branch", ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
ax.text(col(0), YB + H + 1.6, "Residual branch", ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
ax.text(2, YT + H + 1.6, "Uncertainty path", ha="left", va="bottom", fontsize=6.4, fontweight="bold", color=INK)
fig.savefig(f"{O}/Fig2.png", dpi=600); fig.savefig(f"{O}/Fig2.pdf"); plt.close(fig)
print("done")
