# -*- coding: utf-8 -*-
"""Reviewer #2 (poin ketiga): DTW-NN dibandingkan dengan baseline forecasting tambahan, pada 50 titik uji kausal yang
SAMA dengan paper: Euclidean-NN (k = 5, jendela 30 hari yang sama — pembanding langsung DTW vs Euclidean), persistence
(arah 7 hari terakhir), causal majority (mayoritas arah 7-hari di masa lalu), AR(1) dengan drift (OLS kausal), dan NIR.

Inferensi utama per TANGGAL UJI (selisih hit dirata-rata atas koin; moving-block bootstrap blok 7 + Diebold-Mariano
termodifikasi), karena koin bergerak bersama dan horizon 7 hari dari titik uji berurutan saling tumpang tindih.
Inferensi per koin (bootstrap koin + Wilcoxon) dan paired t-test paper ikut dicetak sebagai pembanding.

Juga memeriksa bahwa reproduksi DTW-NN = angka paper (dtw_nn_forecast.csv) koin per koin.
Output: 4_Results/revision_output/out_r2_forecast_baselines.txt + r2_forecast_<window>.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from common import MAIN, OUT, W1, backtest_panel, dm_test, load_panel, paired_forecast_summary

sys.stdout.reconfigure(encoding="utf-8")
lines = []


def P(s=""):
    print(s); lines.append(s)


NAMES = {"dtw_nn": "DTW-NN (paper)", "euc_nn": "Euclidean-NN", "persistence": "Persistence (last 7 days)",
         "causal_majority": "Causal majority", "ar1": "AR(1) with drift", "nir": "No-information rate"}
for wname, base in (("main", MAIN), ("robustness", W1)):
    X, R, coins = load_panel(base)
    acc, hits = backtest_panel(R, X, coins)
    paper = pd.read_csv(base + "/dtw_nn_forecast.csv").set_index("coin_id")["rolling_directional_accuracy"]
    dev = np.abs(acc.set_index("coin_id")["dtw_nn"] - paper.reindex(acc.coin_id).to_numpy()).max()
    P("=" * 100)
    P("%s window: %d koin, %d titik uji per koin | reproduksi DTW-NN vs paper: selisih maks %.2e | NIR = always-%s" % (
        wname.upper(), len(acc), int(acc.n_trials.min()), dev, acc.attrs["nir_class"]))
    P("-" * 100)
    for k, v in NAMES.items():
        P("  %-28s mean %.1f%%  median %.1f%%" % (v, 100 * acc[k].mean(), 100 * acc[k].median()))
    t = ttest_rel(acc.dtw_nn, acc.nir)
    d_t = (hits["dtw_nn"] - hits["nir"]).mean(axis=0)
    P("  (paper: paired t per koin DTW-NN vs NIR t = %.2f, p = %.4f | per tanggal uji: DM = %.2f, p = %.4f; "
      "autokorelasi lag-1 d_t = %.2f)" % (t.statistic, t.pvalue, *dm_test(d_t), np.corrcoef(d_t[1:], d_t[:-1])[0, 1]))
    s = paired_forecast_summary(acc, hits)
    P("  DTW-NN dikurangi baseline (positif = DTW-NN lebih baik). UTAMA per tanggal uji: block-bootstrap CI + DM;")
    P("  [pembanding per koin: bootstrap koin CI + Wilcoxon]")
    for r in s.itertuples():
        P("    vs %-26s %+.1f pp  95%% CI [%+.1f, %+.1f]  DM %+.2f p %.4f  %-26s [koin: CI %+.1f..%+.1f, Wilcoxon p %.4f]" % (
            NAMES[r.baseline], 100 * r.mean_diff, 100 * r.ci_lo, 100 * r.ci_hi, r.dm_stat, r.dm_p, r.verdict,
            100 * r.coin_ci_lo, 100 * r.coin_ci_hi, r.wilcoxon_p))
    acc.to_csv(OUT + "/r2_forecast_%s.csv" % wname, index=False)
    s.insert(0, "window", wname); s.to_csv(OUT + "/r2_forecast_summary_%s.csv" % wname, index=False)
open(OUT + "/out_r2_forecast_baselines.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
