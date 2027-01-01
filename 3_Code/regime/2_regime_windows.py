# -*- coding: utf-8 -*-
"""Reviewer #2 (poin kedua): validasi pada periode pasar yang TIDAK tumpang tindih dan mewakili rezim berbeda.

2 Nov 2026: sumber jendela 2021-22 ... 2024-25 diganti dari Yahoo Finance ke Binance Vision (CC BY-NC-SA 4.0, riset
akademik diizinkan; Yahoo ToS 2(d) melarang pengumpulan otomatis). Data: 1_fetch_binance.py + 1b_substitutes.py; uji
sumber kini Binance vs CoinGecko pada koin yang sama. Versi Yahoo diarsipkan di _arsip_yahoo_2Nov/ dan
revision_output/_arsip_rezim_yahoo50_2Nov/. Catatan di bawah ini (versi Yahoo) tetap berlaku untuk prosedurnya.

Empat jendela 365 hari berurutan sebelum jendela utama (18 Jul - 17 Jul, sama dengan paper) dari data Yahoo Finance yang
sudah divalidasi (1_fetch_yahoo.py), jendela utama paper (CoinGecko, 50 koin), plus replikasi jendela utama dengan data
Yahoo (cek konsistensi penyedia; TIDAK ikut digabung karena tumpang tindih dengan jendela utama).
Prosedur SAMA dengan paper: gate cakupan >= 90% (harga tidak positif = hilang), tanggal lengkap untuk semua koin,
log-return, z-normalisasi per koin (ddof = 0), DTW pita 10%, grid uji adil 4 linkage x K = 2..6, DTW-NN dan baseline
forecasting pada 50 titik uji kausal. Statistik = revision/common.py (setengah-sampel koin; inferensi forecasting per
tanggal uji).
Label rezim (aturan yang ditetapkan sebelum melihat hasil, versi pertama skrip ini): log-return tahunan BTC > +20% = bull,
< -20% = bear, selain itu sideways. Median koin dan porsi koin naik dicetak sebagai konteks (luas pasar).

31 Okt 2026 (permintaan penulis): setiap jendela Yahoo kini 50 koin dengan kuota kategori Tabel I; koin paper tanpa deret
Yahoo yang valid dan lengkap diganti koin terbesar berikutnya dari kategori yang sama (aturan di 1b_substitutes.py,
daftar per jendela di 2_Dataset/regime/window_universe.csv). Uji sumber data: jendela utama dihitung dua kali pada koin yang
SAMA (koin paper yang lolos validasi Yahoo), sekali dengan harga Yahoo dan sekali dengan harga CoinGecko paper. Hasil versi
39-44 koin (30 Okt) diarsipkan di revision_output/_arsip_rezim_44koin_30Okt/.

Output: 4_Results/revision_output/out_r4_regime.txt + r4_regime_summary.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "revision"))
from common import (CATEGORY, KS, LINKAGES, MAIN, OUT, backtest_panel, coin_resample, dtw_matrix, euc_matrix,
                    grid_advantages, load_panel, long_run_var, paired_forecast_summary, summarise)

sys.stdout.reconfigure(encoding="utf-8")
FT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RG = os.path.join(FT, "2_Dataset", "regime")
Y = pd.concat([pd.read_csv(os.path.join(RG, f), parse_dates=["date"]) for f in (
    "binance_daily.csv", "binance_daily_substitutes.csv")])
VAL = pd.read_csv(os.path.join(RG, "binance_validation.csv"))
VALID = set(VAL[VAL.valid].coin_id)
WU = pd.read_csv(os.path.join(RG, "window_universe.csv"))
# --binance-only (2 Nov): salinan repo tanpa data CoinGecko -> hanya empat jendela Binance, tanpa gabungan, output
# berakhiran _binance_only (hasil paper tidak tertimpa). Tanpa opsi ini perilakunya sama persis dengan sebelumnya.
ONLY_BINANCE = "--binance-only" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
B = int(ARGS[0]) if ARGS else 1000
SUFFIX = "_binance_only" if ONLY_BINANCE else ""
WINDOWS = [("2021-22", "2021-07-18", "2022-07-17", "binance50"), ("2022-23", "2022-07-18", "2023-07-17", "binance50"),
           ("2023-24", "2023-07-18", "2024-07-17", "binance50"), ("2024-25", "2024-07-18", "2025-07-17", "binance50"),
           ("2025-26 main (paper, CoinGecko)", "2025-07-18", "2026-07-17", "paper"),
           ("2025-26 source check: Binance prices", "2025-07-18", "2026-07-17", "binance_valid"),
           ("2025-26 source check: CoinGecko prices", "2025-07-18", "2026-07-17", "paper_valid")]
POOLED = [w[0] for w in WINDOWS[:5]]   # lima jendela tak tumpang tindih
if ONLY_BINANCE:
    WINDOWS = WINDOWS[:4]
SLUG = {"2025-26 main (paper, CoinGecko)": "2025-26", "2025-26 source check: Binance prices": "2025-26_source_binance",
        "2025-26 source check: CoinGecko prices": "2025-26_source_coingecko"}
lines = []


def P(s=""):
    print(s); lines.append(s)


def binance_panel(a, b, coins=None):
    """Panel Binance (nama fungsi lama dipertahankan): coins = daftar 50 koin jendela (window_universe.csv); None = koin paper yang lolos validasi dan
    cakupan (uji sumber data). Gerbang cakupan, irisan tanggal, dan z-normalisasi sama dengan pipeline paper."""
    days = pd.date_range(a, b, freq="D")
    pool = VALID if coins is None else set(coins)
    sub = Y[Y.coin_id.isin(pool) & Y.date.isin(days)].drop_duplicates(["date", "coin_id"])
    price = sub.pivot(index="date", columns="coin_id", values="close").reindex(days)
    price = price.where(price > 0)
    cov = price.notna().sum() / len(days)
    # 2 Nov: aturan cakupan sama dengan binance_data.covers (harga ada di hari pertama & terakhir, cakupan >= 90%)
    keep = sorted(c for c in cov.index if cov[c] >= 0.90 and price[c].iloc[0] > 0 and price[c].iloc[-1] > 0)
    excluded = sorted(set(pool) - set(keep))
    assert coins is None or not excluded, "koin window_universe.csv gagal gerbang cakupan: %s" % excluded
    price = price[keep].dropna(how="any")
    ret = np.log(price / price.shift(1)).dropna(how="any")
    z = (ret - ret.mean()) / ret.std(ddof=0)
    flat = [c for c in z.columns if not np.isfinite(z[c]).all()]
    coins = [c for c in z.columns if c not in flat]
    return (z[coins].T.to_numpy(float), ret[coins].T.to_numpy(float), coins, excluded + flat,
            price.index.min().date(), price.index.max().date())


def regime_label(btc):
    return "bull" if btc > 0.20 else "bear" if btc < -0.20 else "sideways"


P("VALIDASI REZIM — jendela Binance 50 koin (%d koin paper lolos validasi Binance + koin pengganti); %d setengah-sampel "
  "koin per jendela" % (len(VALID), B))
rows, pool_fc, pool_cl = [], {}, {}
same_coins = None
t0 = time.time()
for name, a, b, src in WINDOWS:
    cat_map, n_sub, subs = CATEGORY, 0, []
    if src == "paper":
        X, R, coins = load_panel(MAIN); excluded = []
        d0, d1 = a, b
    elif src == "paper_valid":          # harga CoinGecko paper, koin yang SAMA dengan uji sumber versi Binance
        X, R, coins = load_panel(MAIN)
        keep = [i for i, c in enumerate(coins) if c in same_coins]
        X, R, coins = X[keep], R[keep], [coins[i] for i in keep]; excluded = sorted(set(CATEGORY) - set(coins))
        d0, d1 = a, b
    elif src == "binance_valid":
        X, R, coins, excluded, d0, d1 = binance_panel(a, b)
        same_coins = set(coins)
    else:
        wu = WU[WU.window == name]
        assert len(wu) == 50, "%s: window_universe.csv tidak berisi 50 koin" % name
        cat_map = wu.set_index("coin_id").category.to_dict()
        subs = list(wu[wu.role != "paper"].itertuples())   # termasuk pengganti cadangan ("substitute (fallback)")
        n_sub = len(subs)
        X, R, coins, excluded, d0, d1 = binance_panel(a, b, list(wu.coin_id))
        assert len(coins) == 50, "%s: %d koin setelah praproses (%s)" % (name, len(coins), excluded)
    y = [cat_map[c] for c in coins]
    cum = pd.Series(R.sum(axis=1), index=coins)
    btc, med, up = float(cum["bitcoin"]), float(cum.median()), float((cum > 0).mean())
    regime = regime_label(btc)
    cats = pd.Series(y).value_counts()
    P("=" * 118)
    P("%s | %s..%s | %d koin, T = %d return | BTC log-return %+.1f%% | median koin %+.1f%% | koin naik %.0f%% -> %s"
      % (name, d0, d1, len(coins), X.shape[1], 100 * btc, 100 * med, 100 * up, regime.upper()))
    P("  dikeluarkan: %s" % (", ".join(excluded) or "-"))
    if subs:
        P("  pengganti (%d): %s" % (n_sub, ", ".join("%s (%s%s)" % (r.symbol, r.category, ", cadangan" if "fallback" in r.role else "")
                                                     for r in subs)))
    P("  kategori: " + ", ".join("%s %d" % (k, v) for k, v in cats.sort_index().items()))
    D_dtw, D_euc = dtw_matrix(X), euc_matrix(X)
    cells = [(m, k) for m in LINKAGES for k in KS]
    g = grid_advantages(X, D_dtw, D_euc, y, cells)
    rs = coin_resample(X, D_dtw, D_euc, y, cells, B=B)
    s = summarise(g, rs)
    for r in s.itertuples():
        P("  %-30s mean %+.4f  95%% CI [%+.4f, %+.4f]  sign %5.1f%%  W/T/L %d/%d/%d  Wilcoxon p %s  %s" % (
            r.index, r.mean_adv, r.ci_coin_lo, r.ci_coin_hi, 100 * r.sign_stability, r.wins, r.ties, r.losses,
            "%.4f" % r.wilcoxon_p if pd.notna(r.wilcoxon_p) else "n/a", r.verdict))
        rows.append(dict(window=name, start=d0, end=d1, n_coins=len(coins), n_substitutes=n_sub, T=X.shape[1], btc_logret=btc,
                         median_logret=med, frac_up=up, regime=regime, part="fair test", item=r.index,
                         value=r.mean_adv, ci_lo=r.ci_coin_lo, ci_hi=r.ci_coin_hi, sign_stability=r.sign_stability,
                         wins=r.wins, ties=r.ties, losses=r.losses, p=r.wilcoxon_p, verdict=r.verdict))
        if name in POOLED:
            se = (r.ci_coin_hi - r.ci_coin_lo) / (2 * 1.96)
            pool_cl.setdefault(r.index, []).append((r.mean_adv, se))
    acc, hits = backtest_panel(R, X, coins)
    fs = paired_forecast_summary(acc, hits)
    P("  forecasting: DTW-NN %.1f%% | Euclidean-NN %.1f%% | AR(1) %.1f%% | causal majority %.1f%% | persistence %.1f%% | "
      "NIR (always-%s) %.1f%%" % (100 * acc.dtw_nn.mean(), 100 * acc.euc_nn.mean(), 100 * acc.ar1.mean(),
                                 100 * acc.causal_majority.mean(), 100 * acc.persistence.mean(), acc.attrs["nir_class"],
                                 100 * acc.nir.mean()))
    for r in fs.itertuples():
        P("    DTW-NN vs %-16s %+.1f pp  95%% CI [%+.1f, %+.1f]  DM %+.2f p %.4f  %s" % (
            r.baseline, 100 * r.mean_diff, 100 * r.ci_lo, 100 * r.ci_hi, r.dm_stat, r.dm_p, r.verdict))
        rows.append(dict(window=name, start=d0, end=d1, n_coins=len(coins), n_substitutes=n_sub, T=X.shape[1], btc_logret=btc,
                         median_logret=med, frac_up=up, regime=regime, part="forecast", item="DTW-NN vs " + r.baseline,
                         value=r.mean_diff, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=r.dm_p, verdict=r.verdict,
                         dtw_acc=r.dtw_acc, baseline_acc=r.baseline_acc, nir_class=acc.attrs["nir_class"]))
        if name in POOLED:
            pool_fc.setdefault(r.baseline, []).append((hits["dtw_nn"] - hits[r.baseline]).mean(axis=0))
    acc.to_csv(OUT + "/r4_forecast_%s%s.csv" % (SLUG.get(name, name), SUFFIX), index=False)
    P("  (%.0f detik)" % (time.time() - t0))

if ONLY_BINANCE:                       # gabungan lima jendela butuh jendela utama (CoinGecko) -> dilewati
    pool_cl, pool_fc = {}, {}
P("=" * 118)
P("GABUNGAN lima jendela tak tumpang tindih (%s)" % "; ".join(POOLED) if not ONLY_BINANCE else
  "GABUNGAN dilewati (--binance-only: jendela utama CoinGecko tidak tersedia)")
P("  uji adil: rata-rata tertimbang invers-varians selisih per jendela (SE dari setengah-sampel), 95% CI normal")
for idx, v in pool_cl.items():
    m = np.array([a for a, _ in v]); se = np.array([b for _, b in v]); w = 1 / se ** 2
    est = float(np.sum(w * m) / np.sum(w)); sep = float(np.sqrt(1 / np.sum(w)))
    pz = 2 * norm.sf(abs(est / sep))
    P("  %-30s pooled %+.4f  95%% CI [%+.4f, %+.4f]  p %.4f | tanda per jendela: %s" % (
        idx, est, est - 1.96 * sep, est + 1.96 * sep, pz, " ".join("+" if a > 0 else "-" for a in m)))
    rows.append(dict(window="pooled (5 windows)", part="fair test pooled", item=idx, value=est, ci_lo=est - 1.96 * sep,
                     ci_hi=est + 1.96 * sep, p=pz))
P("  forecasting: deret selisih hit per tanggal uji digabung (5 x 50 tanggal); varians = jumlah varians long-run per jendela")
for base, series in pool_fc.items():
    n_w = np.array([len(s) for s in series]); N = n_w.sum()
    est = float(np.concatenate(series).mean())
    var = sum((len(s) / N) ** 2 * long_run_var(s) / len(s) for s in series)   # jendela berjauhan -> independen
    sep = float(np.sqrt(var)); pz = 2 * norm.sf(abs(est / sep))
    P("    DTW-NN vs %-16s pooled %+.1f pp  95%% CI [%+.1f, %+.1f]  p %.4f | per jendela: %s" % (
        base, 100 * est, 100 * (est - 1.96 * sep), 100 * (est + 1.96 * sep), pz,
        " ".join("%+.1f" % (100 * s.mean()) for s in series)))
    rows.append(dict(window="pooled (5 windows)", part="forecast pooled", item="DTW-NN vs " + base, value=est,
                     ci_lo=est - 1.96 * sep, ci_hi=est + 1.96 * sep, p=pz))
pd.DataFrame(rows).to_csv(OUT + "/r4_regime_summary%s.csv" % SUFFIX, index=False)
open(OUT + "/out_r4_regime%s.txt" % SUFFIX, "w", encoding="utf-8").write("\n".join(lines) + "\n")
