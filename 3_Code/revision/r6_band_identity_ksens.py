# -*- coding: utf-8 -*-
"""Reviewer #1 poin 7 (pita sempit ~ Euclidean) dan cek klaim pilot k pada DTW-NN.

  [A] Per pita Sakoe-Chiba: seberapa mirip partisi DTW dengan partisi Euclidean (ARI antar partisi, jumlah partisi
      identik) pada average & complete x K = 2..6, plus korelasi Spearman antar matriks jarak.
  [B] Sensitivitas jumlah analog k = 3..10 pada DTW-NN (backtest kausal yang sama), jendela utama dan robustness.
Output: 4_Results/revision_output/out_r6_band_identity_ksens.txt
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

import common
from common import KS, MAIN, OUT, W1, cluster, dtw_matrix, euc_matrix, load_panel

sys.stdout.reconfigure(encoding="utf-8")
lines = []


def P(s=""):
    print(s); lines.append(s)


X, R, coins = load_panel(MAIN)
T = X.shape[1]; De = euc_matrix(X); iu = np.triu_indices(len(coins), 1)
P("[A] MAIN — kemiripan partisi DTW vs Euclidean per pita (average & complete, K = 2..6 = 10 sel)")
rows = []
for band, label in [(0.02, "2%"), (0.05, "5%"), (0.10, "10%"), (0.15, "15%"), (0.20, "20%"), (0.30, "30%"), (None, "none")]:
    Db = dtw_matrix(X, radius=max(1, int(band * T))) if band is not None else dtw_matrix(X, band=None)
    aris = [adjusted_rand_score(cluster(Db, k, m), cluster(De, k, m)) for m in ("average", "complete") for k in KS]
    rho = spearmanr(Db[iu], De[iu]).correlation
    rows.append(dict(band=label, radius=max(1, int(band * T)) if band else T, spearman=rho, mean_ari=np.mean(aris),
                     identical=int(np.sum(np.isclose(aris, 1.0)))))
    P("  pita %-4s radius %3s hari | Spearman(D_DTW, D_Euc) %.4f | ARI partisi DTW-Euclidean rata-rata %.3f | "
      "partisi identik %d/10" % (label, rows[-1]["radius"] if band else "-", rho, np.mean(aris), rows[-1]["identical"]))
pd.DataFrame(rows).to_csv(OUT + "/r6_band_identity.csv", index=False)

P(); P("[B] DTW-NN — sensitivitas jumlah analog k (backtest kausal yang sama, 50 titik uji per koin)")
for wname, base in (("main", MAIN), ("robustness", W1)):
    X, R, coins = load_panel(base)
    accs = {}
    for k in range(3, 11):
        common.K_NN = k
        acc, hits = common.backtest_panel(R, X, coins)
        accs[k] = (acc.dtw_nn.mean(), acc.euc_nn.mean(), acc.nir.mean(), int(acc.n_trials.min()))
    common.K_NN = 5
    P("  %-10s " % wname + " | ".join("k=%d DTW %.1f%% (Euc %.1f%%, %d titik uji)" % (k, 100 * a, 100 * e, n)
                                       for k, (a, e, _, n) in accs.items()))
    ok = {k: v for k, v in accs.items() if v[3] == 50}   # k yang tetap punya 50 titik uji (kandidat >= k)
    P("  %-10s NIR %.1f%% | rentang DTW-NN atas k = %d..%d (50 titik uji penuh): %.1f-%.1f%% | k = 5: %.1f%% | "
      "jumlah jendela kandidat per titik uji: 9-10" % (
        wname, 100 * accs[5][2], min(ok), max(ok), 100 * min(v[0] for v in ok.values()), 100 * max(v[0] for v in ok.values()),
        100 * accs[5][0]))
open(OUT + "/out_r6_band_identity_ksens.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
