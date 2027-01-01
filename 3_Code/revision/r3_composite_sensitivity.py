# -*- coding: utf-8 -*-
"""Reviewer #2 (poin keempat): asumsi & bobot composite score, termasuk dampak komponen stabilitas yang tidak membedakan.

Skor dihitung ulang dari komponen yang tersimpan di composite_score.csv (risk_component, sharpe_norm,
dtw_horizon_stability, recovery_norm, liquidity_norm) dengan bobot paper 0,30/0,25/0,20/0,15/0,10, lalu:
  (a) tanpa stabilitas (bobot sisa dinormalisasi ulang), (b) bobot sama, (c) 10.000 vektor bobot acak Dirichlet(1,...,1)
  (d) ranking satu komponen saja. Ukuran: Spearman rho dengan ranking paper, keanggotaan top-3/top-5, peringkat TRX.
Output: 4_Results/revision_output/out_r3_composite_sensitivity.txt
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import MAIN, OUT, W1

sys.stdout.reconfigure(encoding="utf-8")
COMP = ["risk_inv", "sharpe_norm", "dtw_horizon_stability", "recovery_norm", "liquidity_norm"]
W0 = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
lines = []
rows = []


def P(s=""):
    print(s); lines.append(s)


for wname, base in (("MAIN (50 coins)", MAIN), ("ROBUSTNESS (49 coins)", W1)):
    c = pd.read_csv(base + "/composite_score.csv")
    c["risk_inv"] = 1 - c["risk_component"]
    M = c[COMP].to_numpy(float)
    s0 = M @ W0
    dev = np.abs(s0 - c["composite_score"]).max()
    r0 = pd.Series(s0, index=c.symbol).rank(ascending=False)
    top3 = set(r0.nsmallest(3).index); top5 = set(r0.nsmallest(5).index)
    P("=" * 100)
    P("%s | rekonstruksi skor dari komponen: selisih maks %.2e | top-3 paper: %s" % (
        wname, dev, ", ".join(r0.nsmallest(3).index)))
    P("stabilitas horizon: min %.3f, max %.3f, %d koin = 1.0" % (c.dtw_horizon_stability.min(), c.dtw_horizon_stability.max(),
                                                               int((c.dtw_horizon_stability == 1).sum())))

    def report(label, w):
        s = M @ (np.asarray(w) / np.sum(w)); r = pd.Series(s, index=c.symbol).rank(ascending=False)
        rho = spearmanr(r0, r).correlation
        P("  %-34s rho %.3f | top-3 %s | top-3 sama: %s | top-5 overlap %d/5 | TRX #%d" % (
            label, rho, ", ".join(r.nsmallest(3).index), set(r.nsmallest(3).index) == top3,
            len(set(r.nsmallest(5).index) & top5), int(r["TRX"])))
        rows.append(dict(window=wname, scheme=label, rho=rho, top3=", ".join(r.nsmallest(3).index),
                         top3_same=set(r.nsmallest(3).index) == top3, top5_overlap=len(set(r.nsmallest(5).index) & top5),
                         trx_rank=int(r["TRX"])))
    report("paper (0.30/0.25/0.20/0.15/0.10)", W0)
    report("tanpa stabilitas (dinormalisasi)", [0.30, 0.25, 0.0, 0.15, 0.10])
    report("bobot sama (5 komponen)", [1, 1, 1, 1, 1])
    report("bobot sama tanpa stabilitas", [1, 1, 0, 1, 1])
    for j, nm in enumerate(COMP):
        w = np.zeros(5); w[j] = 1
        if nm != "dtw_horizon_stability":
            report("hanya %s" % nm, w)
    rng = np.random.default_rng(2026)
    rhos, same3, trx1, trx3, top5ov = [], 0, 0, 0, []
    ND = 10000
    for _ in range(ND):
        w = rng.dirichlet(np.ones(5)); s = M @ w; r = pd.Series(s, index=c.symbol).rank(ascending=False)
        rhos.append(spearmanr(r0, r).correlation); t3 = set(r.nsmallest(3).index)
        same3 += t3 == top3; trx1 += r["TRX"] == 1; trx3 += r["TRX"] <= 3; top5ov.append(len(set(r.nsmallest(5).index) & top5))
    rhos = np.array(rhos)
    P("  Dirichlet(1,...,1), %d vektor bobot: Spearman rho median %.3f [P5 %.3f, P95 %.3f]; top-3 identik %.1f%%; "
      "TRX #1 %.1f%%, TRX di top-3 %.1f%%; rata-rata overlap top-5 %.2f/5" % (
          ND, np.median(rhos), np.percentile(rhos, 5), np.percentile(rhos, 95), 100 * same3 / ND, 100 * trx1 / ND,
          100 * trx3 / ND, np.mean(top5ov)))
    rows.append(dict(window=wname, scheme="Dirichlet(1,...,1) x %d" % ND, rho=float(np.median(rhos)),
                     rho_p5=float(np.percentile(rhos, 5)), rho_p95=float(np.percentile(rhos, 95)), top3_same=same3 / ND,
                     trx_top1=trx1 / ND, trx_top3=trx3 / ND, top5_overlap=float(np.mean(top5ov)),
                     stab_min=float(c.dtw_horizon_stability.min()), stab_n1=int((c.dtw_horizon_stability == 1).sum())))
pd.DataFrame(rows).to_csv(OUT + "/r3_composite_sensitivity.csv", index=False)
open(OUT + "/out_r3_composite_sensitivity.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
