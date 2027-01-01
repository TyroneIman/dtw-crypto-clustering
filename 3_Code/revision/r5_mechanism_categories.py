# -*- coding: utf-8 -*-
"""Reviewer #1 (poin 1 dan 8) dan reviewer #2 (poin 1 dan 5): bukti mekanisme "task mismatch" dan validitas kategori.

  [A] Struktur lead-lag: korelasi silang return antar pasangan koin pada lag -7..+7 hari. Bila hampir semua pasangan
      mencapai korelasi tertinggi di lag 0, gerak bersama bersifat SIMULTAN dan tidak ada pergeseran waktu untuk
      diselaraskan DTW.
  [B] Jalur warping DTW (pita 10% = 36 hari dan 2% = 7 hari): seberapa jauh jalur optimal bergeser dari diagonal.
  [C] Validitas tujuh kategori sebagai acuan eksternal: korelasi rata-rata di dalam vs antar kategori, uji permutasi
      label kategori, serta porsi varians komponen utama pertama (faktor pasar).
  [D] Versi perangkat lunak (tabel implementasi).
Jendela: utama (50 koin, paper) + robustness (49 koin) + empat jendela rezim Binance (hanya [A] dan [C]).
2 Nov 2026: jendela rezim memakai data Binance Vision (versi Yahoo diarsipkan, lihat 3_Code/regime/binance_data.py).
31 Okt 2026: jendela Yahoo memakai 50 koin yang sama dengan analisis rezim (2_Dataset/regime/window_universe.csv: koin
paper yang valid + koin pengganti, kategori pengganti dari berkas itu). Versi 30 Okt diarsipkan di
revision_output/_arsip_rezim_44koin_30Okt/.
Output: 4_Results/revision_output/out_r5_mechanism_categories.txt
"""
import os
import sys

import numpy as np
import pandas as pd
from tslearn.metrics import dtw_path

from common import CATEGORY, MAIN, OUT, W1, load_panel

sys.stdout.reconfigure(encoding="utf-8")
FT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LAGS = range(-7, 8)
lines = []


def P(s=""):
    print(s); lines.append(s)


def binance_panel(a, b, wname):
    rg = os.path.join(FT, "2_Dataset", "regime")
    Y = pd.concat([pd.read_csv(os.path.join(rg, f), parse_dates=["date"]) for f in ("binance_daily.csv",
                                                                                 "binance_daily_substitutes.csv")])
    wu = pd.read_csv(os.path.join(rg, "window_universe.csv"))
    wu = wu[wu.window == wname]
    assert len(wu) == 50, wname
    days = pd.date_range(a, b, freq="D")
    price = Y[Y.coin_id.isin(set(wu.coin_id)) & Y.date.isin(days)].drop_duplicates(["date", "coin_id"]).pivot(
        index="date", columns="coin_id", values="close").reindex(days)
    price = price.where(price > 0)
    price = price[sorted(c for c in price.columns if price[c].notna().mean() >= 0.90 and price[c].iloc[0] > 0
                         and price[c].iloc[-1] > 0)].dropna(how="any")
    ret = np.log(price / price.shift(1)).dropna(how="any")
    z = (ret - ret.mean()) / ret.std(ddof=0)
    z = z[[c for c in z.columns if np.isfinite(z[c]).all()]]
    assert z.shape[1] == 50, "%s: %d koin" % (wname, z.shape[1])
    return z.T.to_numpy(float), list(z.columns), wu.set_index("coin_id").category.to_dict()


def ccf(x, y, k):
    """corr(x_t, y_{t+k})."""
    if k > 0:
        return np.corrcoef(x[:-k], y[k:])[0, 1]
    if k < 0:
        return np.corrcoef(x[-k:], y[:k])[0, 1]
    return np.corrcoef(x, y)[0, 1]


def leadlag(X, coins, label, cat=CATEGORY):
    stable = np.array([cat[c] == "Stablecoin" for c in coins])
    rows = []
    for i in range(len(coins)):
        for j in range(i + 1, len(coins)):
            c = np.array([ccf(X[i], X[j], k) for k in LAGS])
            k0 = list(LAGS).index(0)
            nz = np.delete(np.abs(c), k0)
            rows.append(dict(both_volatile=not (stable[i] or stable[j]), r0=c[k0], best_lag=list(LAGS)[int(np.argmax(np.abs(c)))],
                             max_nonzero=float(nz.max())))
    d = pd.DataFrame(rows)
    for sub, nm in ((d, "semua pasangan"), (d[d.both_volatile], "pasangan non-stablecoin")):
        P("  [A] %-22s %-24s n=%4d | puncak |korelasi silang| di lag 0: %5.1f%% | median r(lag 0) %.3f | "
          "median maks |r| lag 1-7 %.3f | pasangan dgn lag lain > lag 0: %.1f%%" % (
              label, nm, len(sub), 100 * (sub.best_lag == 0).mean(), sub.r0.median(), sub.max_nonzero.median(),
              100 * (sub.max_nonzero > sub.r0.abs()).mean()))
    return d


def categories(X, coins, label, n_perm=10000, seed=3, cat=CATEGORY):
    R = np.corrcoef(X); cats = np.array([cat[c] for c in coins])
    iu = np.triu_indices(len(coins), 1)

    def stat(lab, mask_pairs):
        same = lab[iu[0]] == lab[iu[1]]
        return R[iu][mask_pairs & same].mean() - R[iu][mask_pairs & ~same].mean()
    rng = np.random.default_rng(seed)
    for excl, nm in ((False, "50/semua koin"), (True, "tanpa stablecoin")):
        keep = np.array([not (excl and c == "Stablecoin") for c in cats])
        mp = keep[iu[0]] & keep[iu[1]]
        obs = stat(cats, mp)
        same = cats[iu[0]] == cats[iu[1]]
        kidx = np.where(keep)[0]; perm = []
        for _ in range(n_perm):   # label diacak HANYA di antara koin yang dipakai
            lab = cats.copy(); lab[kidx] = rng.permutation(cats[kidx]); perm.append(stat(lab, mp))
        perm = np.array(perm)
        p = (1 + np.sum(perm >= obs)) / (n_perm + 1)
        P("  [C] %-22s %-16s r di dalam kategori %.3f vs antar kategori %.3f | selisih %+.3f | permutasi p %.4f" % (
            label, nm, R[iu][mp & same].mean(), R[iu][mp & ~same].mean(), obs, p))
    for cat in sorted(set(cats)):
        m = cats == cat; o = ~m & (cats != "Stablecoin") if cat != "Stablecoin" else ~m
        w = R[np.ix_(m, m)][np.triu_indices(m.sum(), 1)].mean() if m.sum() > 1 else np.nan
        P("      %-22s n=%2d  r di dalam %.3f | r dengan koin lain (non-stablecoin) %.3f" % (cat, m.sum(), w, R[np.ix_(m, o)].mean()))
    for excl in (False, True):
        keep = np.array([not (excl and c == "Stablecoin") for c in cats])
        ev = np.linalg.eigvalsh(np.corrcoef(X[keep]))[::-1]
        P("  [C] %-22s PC1 menjelaskan %.1f%% varians (%s; PC2 %.1f%%)" % (
            label, 100 * ev[0] / ev.sum(), "tanpa stablecoin" if excl else "semua koin", 100 * ev[1] / ev.sum()))


def warping(X, coins, label):
    stable = np.array([CATEGORY[c] == "Stablecoin" for c in coins])
    T = X.shape[1]
    for band, r in ((0.10, max(2, int(0.10 * T))), (0.02, max(1, int(0.02 * T)))):
        rows = []
        for i in range(len(coins)):
            for j in range(i + 1, len(coins)):
                path, _ = dtw_path(X[i], X[j], global_constraint="sakoe_chiba", sakoe_chiba_radius=r)
                off = np.abs(np.array([a - b for a, b in path]))
                rows.append(dict(both_volatile=not (stable[i] or stable[j]), mean_off=off.mean(), max_off=off.max(),
                                 frac_off=(off > 0).mean(), extra=len(path) - T))
        d = pd.DataFrame(rows)
        v = d[d.both_volatile]
        P("  [B] %-22s pita %2.0f%% (%2d hari) | pasangan non-stablecoin n=%d: median rata-rata pergeseran %.1f hari, "
          "median pergeseran maks %.0f hari (P90 %.0f), median porsi langkah di luar diagonal %.0f%%; "
          "semua pasangan: median rata-rata pergeseran %.1f hari" % (
              label, 100 * band, r, len(v), v.mean_off.median(), v.max_off.median(), v.max_off.quantile(0.9),
              100 * v.frac_off.median(), d.mean_off.median()))


# --binance-only (2 Nov): salinan repo tanpa data CoinGecko -> hanya empat jendela Binance (output terpisah)
ONLY_BINANCE = "--binance-only" in sys.argv
P("MEKANISME DAN VALIDITAS KATEGORI")
for label, src in (() if ONLY_BINANCE else (("MAIN (50 coins)", MAIN), ("ROBUSTNESS (49 coins)", W1))):
    X, _, coins = load_panel(src)
    P("=" * 110); P("%s | T = %d" % (label, X.shape[1]))
    leadlag(X, coins, label)
    warping(X, coins, label)
    categories(X, coins, label)
for label, a, b in (("2021-22 (Binance)", "2021-07-18", "2022-07-17"), ("2022-23 (Binance)", "2022-07-18", "2023-07-17"),
                    ("2023-24 (Binance)", "2023-07-18", "2024-07-17"), ("2024-25 (Binance)", "2024-07-18", "2025-07-17")):
    X, coins, cat = binance_panel(a, b, label.split()[0])
    P("=" * 110); P("%s | %d koin, T = %d" % (label, len(coins), X.shape[1]))
    leadlag(X, coins, label, cat)
    categories(X, coins, label, n_perm=2000, cat=cat)

P("=" * 110)
import numba, scipy, sklearn, tslearn  # noqa: E402
P("[D] Python %s | NumPy %s | pandas %s | SciPy %s | scikit-learn %s | tslearn %s | Numba %s" % (
    sys.version.split()[0], np.__version__, pd.__version__, scipy.__version__, sklearn.__version__, tslearn.__version__,
    numba.__version__))
open(OUT + "/out_r5_mechanism_categories%s.txt" % ("_binance_only" if ONLY_BINANCE else ""), "w", encoding="utf-8").write("\n".join(lines) + "\n")
