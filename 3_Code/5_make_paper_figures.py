# -*- coding: utf-8 -*-
"""IEEE paper figures from the FINAL 50-coin (W2) run."""

# --- resolusi path portabel: cari akar paket Final_Thesis, fallback ke path absolut lama ---
import os as _os
def _findroot(_d):
    for _ in range(6):
        if _os.path.isdir(_os.path.join(_d, "2_Dataset")):
            return _d
        _d = _os.path.dirname(_d)
    return None
_FT = _findroot(_os.path.dirname(_os.path.abspath(__file__)))
def _R(rel, fallback):
    """Kembalikan path di dalam paket bila tersedia, kalau tidak pakai path lama."""
    if _FT:
        p = _os.path.join(_FT, *rel.split("/"))
        if _os.path.exists(p) or _os.path.isdir(_os.path.dirname(p)):
            return p
    return fallback
# --- akhir resolusi path ---

import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W2 = _R("4_Results/analysis_results", r"<local>\Pre-Thesis\code\window2_pol\analysis_results")
W1 = _R("6_Robustness_W1/analysis_results", r"<local>\FinalReport_PreThesis\Code\analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>\Pre-Thesis\code\window2_pol\coin_universe.csv")
OUT = _R("5_Figures", r"<local>\Pre-Thesis\paper_output\figs_w2")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
})
C_DTW, C_EUC, C_PEA = "#1b6ca8", "#e07b39", "#7a7a7a"
RED, GREEN = "#c0392b", "#1e8449"
CAT_COLORS = {"Large-Cap": "#1f77b4", "DeFi": "#ff7f0e", "Infrastructure/L1-L2": "#2ca02c",
              "Stablecoin": "#9467bd", "Meme": "#d62728", "Exchange/GameFi": "#8c564b",
              "Privacy/Pay/Storage": "#17becf"}


def save(fig, name):
    p = os.path.join(OUT, name); fig.savefig(p); plt.close(fig); print("saved", name)


uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
sym = uni.set_index("coin_id")["symbol"].to_dict()

# ---------- FIG: silhouette + DBI vs K ----------
k = pd.read_csv(os.path.join(W2, "baseline_all_k.csv"))
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for col, c, lbl, mk in (("DTW", C_DTW, "DTW", "o"), ("Euclidean", C_EUC, "Euclidean", "s"),
                        ("Pearson_1_minus_r", C_PEA, "Pearson(1−r)", "^")):
    sub = k[k.metric == col]
    axes[0].plot(sub.k, sub.silhouette_score, marker=mk, color=c, lw=1.8, ms=6, label=lbl)
    ls = "-" if col == "DTW" else ("--" if col == "Euclidean" else ":")
    axes[1].plot(sub.k, sub.davies_bouldin_score, marker=mk, color=c, lw=1.8, ms=6, label=lbl, ls=ls)
axes[0].axhline(.40, color=RED, ls="--", lw=1.1)
axes[0].text(5.55, .405, "0.40 target", color=RED, fontsize=8)
axes[0].set_title("(a) Silhouette (each metric's own D)")
axes[0].set_xlabel("K"); axes[0].set_ylabel("Silhouette"); axes[0].legend(fontsize=8)
axes[1].set_title("(b) Davies–Bouldin (shared feature space)")
axes[1].set_xlabel("K"); axes[1].set_ylabel("DBI (lower is better)"); axes[1].legend(fontsize=8)
for ax in axes: ax.set_xticks([2, 3, 4, 5, 6])
axes[1].annotate("Euclidean & Pearson\ncoincide exactly", xy=(4, .8342), xytext=(4.35, 1.05),
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.3), color=RED, fontsize=8, ha="center")
save(fig, "pf2_silhouette.png")

# ---------- FIG: PCA ----------
plr = pd.read_csv(os.path.join(W2, "processed_log_returns.csv"))
Z = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()
X = Z.T.to_numpy(float)
Xc = X - X.mean(0)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
P = U[:, :2] * S[:2]
var = (S**2 / (S**2).sum())[:2] * 100
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for i, c in enumerate(Z.columns):
    cc = CAT_COLORS.get(cat.get(c, ""), "#999")
    st = cat.get(c) == "Stablecoin"
    ax.scatter(P[i, 0], P[i, 1], s=70 if st else 40, color=cc,
               edgecolor="black", lw=.6, zorder=3 if st else 2)
    if st or sym.get(c) in ("BTC", "ETH", "ZEC", "TRX", "POL"):
        ax.annotate(sym.get(c, c), (P[i, 0], P[i, 1]), fontsize=7.5,
                    xytext=(4, 3), textcoords="offset points")
hs = [plt.Line2D([0], [0], marker="o", ls="", color=v, label=kk, ms=7) for kk, v in CAT_COLORS.items()]
ax.legend(handles=hs, fontsize=7.5, loc="upper left", framealpha=.9)
ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)"); ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
ax.set_title("PCA of z-normalized returns — 50 coins")
save(fig, "pf2_pca.png")

# ---------- FIG: forecast distribution + NIR ----------
fc = pd.read_csv(os.path.join(W2, "dtw_nn_forecast.csv"))
a = fc["rolling_directional_accuracy"] * 100
fig, ax = plt.subplots(figsize=(6.8, 3.9))
ax.axvspan(55, 65, color=GREEN, alpha=.12, zorder=0)
ax.hist(a, bins=np.arange(30, 82, 4), color=C_DTW, edgecolor="black", lw=.7)
ax.axvline(50, color="black", ls="--", lw=1.3)
ax.axvline(a.mean(), color=RED, lw=1.8)
ax.axvline(59.9, color="#6d28d9", lw=1.8, ls="-.")
ax.text(50, ax.get_ylim()[1]*.95, " 50% coin-flip\n (wrong benchmark)", fontsize=8, va="top")
ax.text(a.mean()-.6, ax.get_ylim()[1]*.72, f"mean {a.mean():.1f}% ", fontsize=8.5, color=RED, ha="right", fontweight="bold")
ax.text(60.3, ax.get_ylim()[1]*.52, " no-information rate 59.9%\n (always-DOWN)", fontsize=8.5, color="#6d28d9", fontweight="bold")
ax.text(63.5, ax.get_ylim()[1]*.93, "55–65% target band", fontsize=8, color=GREEN, ha="center")
ax.set_xlabel("Rolling directional accuracy (%)"); ax.set_ylabel("Coins")
ax.set_title("DTW-NN directional accuracy — 50 coins, 50 trials each")
save(fig, "pf2_forecast.png")

# ---------- FIG: composite ranked ----------
comp = pd.read_csv(os.path.join(W2, "composite_score.csv")).sort_values("composite_score", ascending=False).reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4))
halves = [comp.iloc[:25], comp.iloc[25:]]
for ax, half, t in zip(axes, halves, ["(a) Ranks 1–25", "(b) Ranks 26–50"]):
    y = np.arange(len(half))
    cols = [CAT_COLORS.get(c, "#999") for c in half.category]
    ax.barh(y, half.composite_score, color=cols, edgecolor="black", lw=.5)
    ax.set_yticks(y); ax.set_yticklabels(half.symbol, fontsize=7.5)
    ax.invert_yaxis(); ax.set_xlim(0, .9); ax.set_title(t); ax.set_xlabel("Composite score")
hs = [plt.Line2D([0], [0], marker="s", ls="", color=v, label=kk, ms=8) for kk, v in CAT_COLORS.items()]
axes[1].legend(handles=hs, fontsize=7.5, loc="lower right")
save(fig, "pf2_composite.png")

# ---------- FIG: base rate, both windows (English, paper style) ----------
def nir(base, n_expected):
    plr = pd.read_csv(os.path.join(base, "processed_log_returns.csv"))
    raw = plr.pivot(index="date", columns="coin_id", values="log_return").sort_index()
    fcx = pd.read_csv(os.path.join(base, "dtw_nn_forecast.csv")).set_index("coin_id")
    Q, H, TR = 30, 7, 50
    downs, accs = [], []
    for c in raw.columns:
        r = raw[c].dropna().to_numpy(float); T = len(r)
        ends = list(range(Q*2+H, T-H))[-TR:]
        if not ends: continue
        acts = np.array([np.sign(np.sum(r[e:e+H])) for e in ends])
        downs.append((acts < 0).mean())
        accs.append(float(fcx.loc[c, "rolling_directional_accuracy"]) if c in fcx.index else np.nan)
    return np.nanmean(accs)*100, np.mean(downs)*100

m1, n1 = nir(W1, 49)
m2, n2 = nir(W2, 50)
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
for ax, (m, n, t, pval) in zip(axes, [(m2, n2, "Main window (50 coins)", "p = 0.92"),
                                       (m1, n1, "Robustness window (49 coins)", "p < 0.0001")]):
    bars = ax.bar(["DTW-NN", "Always-DOWN\n(no-information)"], [m, n],
                  color=[C_DTW, "#a63d33"], width=.55, edgecolor="black", lw=.7)
    ax.axhspan(55, 65, color=GREEN, alpha=.12, zorder=0)
    ax.axhline(50, color="black", ls="--", lw=1.1)
    for b, v in zip(bars, [m, n]):
        ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 76); ax.set_title(t, fontsize=10)
    ax.text(.5, .08, pval, transform=ax.transAxes, ha="center", fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=.3", fc="white", ec="#a63d33"))
axes[0].set_ylabel("Directional accuracy (%)")
save(fig, "pf2_baserate.png")
print("ALL FIGURES ->", OUT)
