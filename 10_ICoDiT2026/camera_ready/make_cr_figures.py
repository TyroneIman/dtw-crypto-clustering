# -*- coding: utf-8 -*-
"""Gambar camera-ready ICoDiT 2026 (30 Okt 2026), mengikuti Springer "Instructions for Authors" (Agu 2026), Sect. 4.5.

- Dirancang pada UKURAN CETAK (lebar maks. teks LNCS 12,2 cm), jadi ukuran huruf di gambar = ukuran huruf tercetak.
  Huruf terkecil 6,5 pt (syarat: tidak lebih kecil dari 6 pt).
- PNG 1200 dpi (syarat line drawing: min. 800 dpi, sebaiknya 1200) + salinan vektor SVG dan PDF untuk penerbit.
- Tetap terbaca dalam hitam-putih (versi cetak): pembeda tiap seri memakai bentuk penanda, jenis garis, atau arsiran,
  bukan warna saja.
- Data & perhitungan SAMA dengan 3_Code/5_make_paper_figures.py dan 10_ICoDiT2026/make_icodit_figures.py.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "revisi_reviewer"))
import hasil_revisi as H   # noqa: E402  (30 Okt: p-value Fig. 5 dari uji Diebold–Mariano)
W2 = os.path.join(FT, "4_Results", "analysis_results")
W1 = os.path.join(FT, "6_Robustness_W1", "analysis_results")
UNI = os.path.join(FT, "2_Dataset", "coin_universe.csv")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)
CM = 1 / 2.54
DPI = 1200

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
    "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--", "grid.linewidth": 0.4,
    "hatch.linewidth": 0.5, "svg.fonttype": "none", "pdf.fonttype": 42,
})
C_DTW, C_EUC, C_PEA = "#1b6ca8", "#e07b39", "#555555"
RED, GREEN, PURPLE = "#c0392b", "#1e8449", "#6d28d9"
CATS = ["Large-Cap", "DeFi", "Infrastructure/L1-L2", "Stablecoin", "Meme", "Exchange/GameFi", "Privacy/Pay/Storage"]
CAT_COLORS = dict(zip(CATS, ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b", "#17becf"]))
CAT_MARKERS = dict(zip(CATS, ["o", "s", "^", "D", "v", "P", "X"]))
CAT_HATCH = dict(zip(CATS, ["", "////", "\\\\\\\\", "xxxx", "....", "----", "oo"]))

uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
sym = uni.set_index("coin_id")["symbol"].to_dict()


def save(fig, name):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=DPI, bbox_inches="tight", pad_inches=0.02,
                    facecolor="white")
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(os.path.join(OUT, name + ".png")).size
    print("saved %-14s %5d x %5d px = %.2f x %.2f cm cetak" % (name, w, h, w / DPI * 2.54, h / DPI * 2.54))


# ---------- Fig. 1: research framework (dua kolom, ukuran cetak) ----------
def fig_framework():
    W, H = 11.8, 8.0                          # cm
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    LW = 0.7
    TXT = dict(fontsize=7, ha="center", va="center", family="serif", color="black")
    LAB = dict(fontsize=6.5, family="serif", color="black")
    BW, BH, TW, TH, DW, DH, GAP = 5.0, 0.74, 1.9, 0.5, 3.2, 1.1, 0.21
    XA, XB = 3.05, 8.75

    def box(x, y, kind, text):
        if kind == "term":
            ax.add_patch(FancyBboxPatch((x - TW / 2 + TH / 2, y - TH / 2), TW - TH, TH,
                                        boxstyle="round,pad=0,rounding_size=%.2f" % (TH / 2), lw=LW, ec="black", fc="white"))
        elif kind == "io":
            o = BH * 0.22
            ax.add_patch(Polygon([(x - BW / 2 + o, y - BH / 2), (x + BW / 2, y - BH / 2), (x + BW / 2 - o, y + BH / 2),
                                  (x - BW / 2, y + BH / 2)], lw=LW, ec="black", fc="white"))
        elif kind == "dec":
            ax.add_patch(Polygon([(x, y + DH / 2), (x + DW / 2, y), (x, y - DH / 2), (x - DW / 2, y)], lw=LW, ec="black", fc="white"))
        else:
            ax.add_patch(Rectangle((x - BW / 2, y - BH / 2), BW, BH, lw=LW, ec="black", fc="white"))
        ax.text(x, y, text, **TXT)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="black", lw=LW, mutation_scale=6))

    colA = [("term", "Start"), ("io", "Import Crypto Dataset\n(CoinGecko + DefiLlama)"),
            ("io", "Set Universe Size\n(N = 50 coins, 365-day window)"),
            ("box", "Data Preprocessing\n(Date Align, Log-Return, Z-Norm)"),
            ("io", "Select Horizon Window\n(7d / 30d / 90d / 365d)"),
            ("box", "Compute Distance Matrix\n(DTW / Euclidean / Pearson(1−r))"),
            ("box", "Hierarchical Clustering\n+ K Selection via Silhouette"),
            ("dec", "All Horizons\nComputed?")]
    colB = [("box", "DTW-NN Forecasting (k = 5)\n+ Composite Score (5-D)"),
            ("box", "AI Agent + Evaluation\n(Validity, Fair Test, NIR)"),
            ("box", "Result Analysis + Conclusion"), ("term", "End")]
    hgt = {"term": TH, "io": BH, "box": BH, "dec": DH}

    def place(col, x, y0=H - 0.12):
        ys, y = [], y0
        for k, _ in col:
            y -= hgt[k] / 2; ys.append(y); y -= hgt[k] / 2 + GAP
        for (k, t), yy in zip(col, ys):
            box(x, yy, k, t)
        return ys
    ya = place(colA, XA)
    hA = sum(hgt[k] for k, _ in colA) + GAP * (len(colA) - 1)
    hB = sum(hgt[k] for k, _ in colB) + GAP * (len(colB) - 1)
    yb = place(colB, XB, H - 0.12 - (hA - hB) / 2)      # kolom kanan dipusatkan vertikal
    for i in range(len(colA) - 1):
        arrow(XA, ya[i] - hgt[colA[i][0]] / 2, XA, ya[i + 1] + hgt[colA[i + 1][0]] / 2)
    for i in range(len(colB) - 1):
        arrow(XB, yb[i] - hgt[colB[i][0]] / 2, XB, yb[i + 1] + hgt[colB[i + 1][0]] / 2)
    # "No": dari sisi kiri keputusan kembali ke Select Horizon Window
    xl = 0.16
    ax.plot([XA - DW / 2, xl, xl], [ya[7], ya[7], ya[4]], color="black", lw=LW)
    arrow(xl, ya[4], XA - BW / 2 + 0.05, ya[4])
    ax.text(XA - DW / 2 - 0.12, ya[7] - 0.08, "No", ha="right", va="top", **LAB)
    # "Yes": dari sisi kanan keputusan, naik di celah antar-kolom, masuk dari sisi kiri kotak pertama kolom kanan
    xm = (XA + BW / 2 + XB - BW / 2) / 2
    ax.plot([XA + DW / 2, xm, xm], [ya[7], ya[7], yb[0]], color="black", lw=LW)
    arrow(xm, yb[0], XB - BW / 2, yb[0])
    ax.text(XA + DW / 2 + 0.12, ya[7] - 0.08, "Yes", ha="left", va="top", **LAB)
    save(fig, "fig1_framework")


# ---------- Fig. 2: silhouette & Davies-Bouldin vs K ----------
def fig_validity():
    k = pd.read_csv(os.path.join(W2, "baseline_all_k.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11.6 * CM, 5.2 * CM))
    style ={"DTW": (C_DTW, "o", "-", "DTW"), "Euclidean": (C_EUC, "s", "--", "Euclidean"),
             "Pearson_1_minus_r": (C_PEA, "^", ":", "Pearson(1−r)")}
    for col, (c, mk, ls, lbl) in style.items():
        sub = k[k.metric == col]
        mfc = "white" if col == "Euclidean" else c
        axes[0].plot(sub.k, sub.silhouette_score, marker=mk, color=c, ls=ls, ms=3.6, mfc=mfc, mew=0.7, label=lbl)
        axes[1].plot(sub.k, sub.davies_bouldin_score, marker=mk, color=c, ls=ls, ms=3.6 if col != "Euclidean" else 5,
                     mfc=mfc, mew=0.7, label=lbl)
    axes[0].axhline(.40, color=RED, ls="-.", lw=0.8)
    axes[0].text(6.05, .412, "0.40 target", color=RED, fontsize=6.5, ha="right")
    axes[0].set_title("(a) Silhouette (own matrix)")
    axes[0].set_xlabel("K"); axes[0].set_ylabel("Silhouette")
    axes[1].set_title("(b) Davies–Bouldin (shared space)")
    axes[1].set_xlabel("K"); axes[1].set_ylabel("DBI (lower is better)")
    axes[1].set_ylim(0.45, 1.32)
    axes[1].annotate("Euclidean and Pearson\ncoincide exactly", xy=(5, .9387), xytext=(4.55, 1.12), fontsize=6.5,
                     color=RED, ha="center", arrowprops=dict(arrowstyle="->", color=RED, lw=0.7))
    for ax in axes:
        ax.set_xticks([2, 3, 4, 5, 6])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, handlelength=3.0, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
    save(fig, "fig2_validity")


# ---------- Fig. 3: PCA ----------
def fig_pca():
    plr = pd.read_csv(os.path.join(W2, "processed_log_returns.csv"))
    Z = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()
    X = Z.T.to_numpy(float); Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = U[:, :2] * S[:2]; var = (S ** 2 / (S ** 2).sum())[:2] * 100
    fig, ax = plt.subplots(figsize=(8.6 * CM, 6.0 * CM))
    off ={"DAI": (-13, -8), "FRAX": (4, 3), "ETH": (-15, -2), "POL": (-6, 5), "USDC": (5, -9), "TUSD": (4, 2),
           "USDT": (-6, 5), "BTC": (4, -6), "ZEC": (4, 2), "TRX": (-6, -9)}
    for i, c in enumerate(Z.columns):
        ct = cat.get(c, "")
        st = ct == "Stablecoin"
        ax.scatter(P[i, 0], P[i, 1], s=22 if st else 13, marker=CAT_MARKERS.get(ct, "o"), color=CAT_COLORS.get(ct, "#999"),
                   edgecolor="black", lw=.4, zorder=3 if st else 2)
        s = sym.get(c, c)
        if st or s in ("BTC", "ETH", "ZEC", "TRX", "POL"):
            ax.annotate(s, (P[i, 0], P[i, 1]), fontsize=6.5, xytext=off.get(s, (4, 3)), textcoords="offset points")
    hs = [Line2D([0], [0], marker=CAT_MARKERS[c], ls="", color=CAT_COLORS[c], mec="black", mew=.4, label=c, ms=4) for c in CATS]
    # legenda di bawah plot (tidak menutupi titik/label); judul internal dihapus karena sudah ada di caption
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, borderpad=.2, labelspacing=.3, handletextpad=.2,
               columnspacing=.8, bbox_to_anchor=(0.5, -0.01))
    ax.set_xlabel("PC1 (%.1f%% var)" % var[0]); ax.set_ylabel("PC2 (%.1f%% var)" % var[1])
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig3_pca")
    return var


# ---------- Fig. 4: distribusi akurasi DTW-NN ----------
def fig_forecast():
    fc = pd.read_csv(os.path.join(W2, "dtw_nn_forecast.csv"))
    a = fc["rolling_directional_accuracy"] * 100
    fig, ax = plt.subplots(figsize=(8.6 * CM, 4.3 * CM))
    ax.axvspan(55, 65, color=GREEN, alpha=.13, zorder=0, lw=0)
    counts, _, _ = ax.hist(a, bins=np.arange(30, 82, 4), color="#b8c9dc", edgecolor="black", lw=.5, zorder=2)
    top = counts.max() + 6.0                 # ruang kosong di atas batang untuk label
    ax.set_ylim(0, top)
    ax.axvline(50, color="black", ls="--", lw=0.9, zorder=3)
    ax.axvline(a.mean(), color=RED, lw=1.1, zorder=3)
    ax.axvline(59.9, color=PURPLE, lw=1.1, ls="-.", zorder=3)
    ax.text(65.4, top - .3, "55–65% target band", fontsize=6.5, color=GREEN, ha="left", va="top")
    ax.text(49.3, top * .62, "50% coin-flip\n(wrong benchmark)", fontsize=6.5, ha="right", va="top")
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.text(a.mean() - .6, top - 1.5, "mean\n%.1f%%" % a.mean(), fontsize=6.5, color=RED, ha="right", va="top", fontweight="bold")
    ax.text(61.0, top - 1.9, "no-information\nrate 59.9%\n(always-DOWN)", fontsize=6.5, color=PURPLE, ha="left", va="top",
            fontweight="bold")
    ax.set_xlabel("Rolling directional accuracy (%)"); ax.set_ylabel("Coins (50 trials each)")
    fig.tight_layout()
    save(fig, "fig4_forecast")
    return a


# ---------- Fig. 5: DTW-NN vs always-DOWN, dua jendela ----------
def fig_baserate():
    def nir(base):
        plr = pd.read_csv(os.path.join(base, "processed_log_returns.csv"))
        raw = plr.pivot(index="date", columns="coin_id", values="log_return").sort_index()
        fcx = pd.read_csv(os.path.join(base, "dtw_nn_forecast.csv")).set_index("coin_id")
        Q, Hh, TR = 30, 7, 50
        downs, accs = [], []
        for c in raw.columns:
            r = raw[c].dropna().to_numpy(float); T = len(r)
            ends = list(range(Q * 2 + Hh, T - Hh))[-TR:]
            if not ends: continue
            acts = np.array([np.sign(np.sum(r[e:e + Hh])) for e in ends])
            downs.append((acts < 0).mean())
            accs.append(float(fcx.loc[c, "rolling_directional_accuracy"]) if c in fcx.index else np.nan)
        return np.nanmean(accs) * 100, np.mean(downs) * 100
    m1, n1 = nir(W1); m2, n2 = nir(W2)
    fig, axes = plt.subplots(1, 2, figsize=(12.0 * CM, 4.4 * CM), sharey=True)   # 30 Okt: 4.9 -> 4.4 cm (batas 15 hal)
    # 30 Okt (revisi): p dari uji Diebold–Mariano termodifikasi per tanggal uji (revisi_reviewer/hasil_revisi.py)
    pm, pr = H.FM.loc["nir"].dm_p, H.FR.loc["nir"].dm_p
    for ax, (m, n, t, pval) in zip(axes, [(m2, n2, "Main window (50 coins)", "DM test p = %.2f" % pm),
                                           (m1, n1, "Robustness window (49 coins)", "DM test p = %.2f" % pr)]):
        ax.axhspan(55, 65, color=GREEN, alpha=.13, zorder=0, lw=0)
        bars = ax.bar(["DTW-NN", "Always-DOWN\n(no-information)"], [m, n], color=[C_DTW, "#e3b5ad"], width=.55,
                      edgecolor="black", lw=.6, zorder=2)
        bars[1].set_hatch("////")
        ax.axhline(50, color="black", ls="--", lw=0.8, zorder=3)
        for b, v in zip(bars, [m, n]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, "%.1f%%" % v, ha="center", fontsize=7, fontweight="bold")
        ax.set_ylim(0, 76); ax.set_title(t)
        ax.text(.5, .07, pval, transform=ax.transAxes, ha="center", fontsize=7, fontweight="bold", zorder=4,
                bbox=dict(boxstyle="round,pad=.25", fc="white", ec="#a63d33", lw=.6))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Directional accuracy (%)")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4_baserate")   # 30 Okt: kini Fig. 4 (distribusi akurasi dihapus)
    return (m2, n2), (m1, n1)


# ---------- Fig. 6: composite score 50 koin ----------
def fig_composite():
    comp = pd.read_csv(os.path.join(W2, "composite_score.csv")).sort_values("composite_score", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0 * CM, 8.8 * CM))
    for ax, half, t in zip(axes, [comp.iloc[:25], comp.iloc[25:]], ["(a) Ranks 1–25", "(b) Ranks 26–50"]):
        y = np.arange(len(half))
        bars = ax.barh(y, half.composite_score, color=[CAT_COLORS.get(c, "#999") for c in half.category],
                       edgecolor="black", lw=.4, height=.72, zorder=2)
        for b, c in zip(bars, half.category):
            b.set_hatch(CAT_HATCH.get(c, ""))
        ax.set_yticks(y); ax.set_yticklabels(half.symbol, fontsize=6.5)
        ax.invert_yaxis(); ax.set_xlim(0, .9); ax.set_title(t); ax.set_xlabel("Composite score")
        ax.grid(axis="y", visible=False)
    hs = [Patch(facecolor=CAT_COLORS[c], edgecolor="black", hatch=CAT_HATCH[c], lw=.4, label=c) for c in CATS]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, handlelength=1.8, handleheight=1.0,
               columnspacing=1.0, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.085, 1, 1))
    save(fig, "fig6_composite")
    return comp


if __name__ == "__main__":
    fig_framework()
    fig_validity()
    var = fig_pca()
    a = pd.read_csv(os.path.join(W2, "dtw_nn_forecast.csv"))["rolling_directional_accuracy"] * 100   # fig_forecast() tidak dipakai lagi
    (m2, n2), (m1, n1) = fig_baserate()
    # cek bahwa angka di gambar = angka di paper
    print("cek: PCA %.1f/%.1f%% | mean %.1f, median %.1f | NIR utama %.1f vs %.1f | robustness %.1f vs %.1f"
          % (var[0], var[1], a.mean(), a.median(), m2, n2, m1, n1))
    # 30 Okt: Fig. 6 (composite 50 koin) dihapus dari paper demi batas 15 halaman; fungsi fig_composite() disimpan
