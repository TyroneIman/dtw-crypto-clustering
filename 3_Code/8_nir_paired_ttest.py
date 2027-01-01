# -*- coding: utf-8 -*-
"""Langkah 8 - No-information rate (NIR) dan paired t-test DTW-NN (Tabel VI paper).

Untuk tiap koin, akurasi arah DTW-NN hasil backtest pipeline (kolom
rolling_directional_accuracy di dtw_nn_forecast.csv) dipasangkan dengan akurasi
aturan buta "selalu DOWN" pada 50 jendela uji yang SAMA dengan pipeline
(test_ends = 50 query-end terakhir, aktual = jumlah log-return 7 hari berikutnya).
Uji-t berpasangan lintas koin: H0 = rata-rata selisih akurasi = 0.

Juga mencetak distribusi akurasi (asal angka 40 / 25 / 15 / 7 di Bagian IV-J)
dan pembagian menurut arah prediksi terkini (asal angka 45 koin, 60,3 vs 55,2).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


def _findroot(d):
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "2_Dataset")):
            return d
        d = os.path.dirname(d)
    return None


FT = _findroot(os.path.dirname(os.path.abspath(__file__)))
Q, H, TR = 30, 7, 50   # = DTW_NN_QUERY_DAYS, DTW_NN_FORECAST_DAYS, BACKTEST_TRIALS di pipeline
OUT = os.path.join(FT, "4_Results", "fairtest_output", "out_nir_ttest.txt")
lines = []


def emit(s=""):
    print(s)
    lines.append(s)


def run(label, res_dir):
    plr = pd.read_csv(os.path.join(res_dir, "processed_log_returns.csv"))
    raw = plr.pivot(index="date", columns="coin_id", values="log_return").sort_index()
    fc = pd.read_csv(os.path.join(res_dir, "dtw_nn_forecast.csv")).set_index("coin_id")
    rows = []
    for c in raw.columns:
        r = raw[c].dropna().to_numpy(float)
        T = len(r)
        ends = list(range(Q * 2 + H, T - H))[-TR:]          # sama dgn pipeline
        act = np.array([np.sum(r[e:e + H]) for e in ends])
        rows.append((c, float(fc.loc[c, "rolling_directional_accuracy"]),
                     float((act < 0).mean()), fc.loc[c, "direction"]))
    df = pd.DataFrame(rows, columns=["coin_id", "dtw_nn_acc", "nir_always_down", "direction_now"])
    t, p = ttest_rel(df.dtw_nn_acc, df.nir_always_down)
    a = (df.dtw_nn_acc * 100).round(0)
    emit("=" * 72)
    emit(label)
    emit("=" * 72)
    emit("koin                          : %d" % len(df))
    emit("akurasi DTW-NN rata-rata      : %.1f %%  (median %.1f, rentang %.0f-%.0f)"
         % (a.mean(), a.median(), a.min(), a.max()))
    emit("NIR (selalu DOWN) rata-rata   : %.1f %%" % (df.nir_always_down.mean() * 100))
    emit("selisih                       : %+.1f pp" % ((df.dtw_nn_acc.mean() - df.nir_always_down.mean()) * 100))
    emit("paired t-test (lintas koin)   : t = %.2f, p = %.4f" % (t, p))
    emit("")
    emit("distribusi akurasi per koin:")
    emit("  >= 55 %%            : %d koin" % (a >= 55).sum())
    emit("     di pita 55-65 %% : %d koin" % ((a >= 55) & (a <= 65)).sum())
    emit("     di atas 65 %%    : %d koin" % (a > 65).sum())
    emit("  < 50 %%             : %d koin" % (a < 50).sum())
    emit("")
    g = df.groupby("direction_now").dtw_nn_acc.agg(["count", "mean"])
    emit("menurut arah prediksi TERKINI (bukan panggilan backtest):")
    for d, rr in g.iterrows():
        emit("  %-5s : %2d koin, rata-rata akurasi backtest %.1f %%" % (d, rr["count"], rr["mean"] * 100))
    emit("")


run("JENDELA UTAMA - 50 koin (18 Jul 2025 - 17 Jul 2026)",
    os.path.join(FT, "4_Results", "analysis_results"))
run("JENDELA ROBUSTNESS - 49 koin (13 Jun 2025 - 12 Jun 2026)",
    os.path.join(FT, "6_Robustness_W1", "analysis_results"))
with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("[ditulis]", OUT)
