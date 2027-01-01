# -*- coding: utf-8 -*-
"""Reviewer #1 poin 3-7 dan reviewer #2 (statistik & ketidakpastian): uji adil dengan selisih berpasangan + CI + Wilcoxon,
di ruang bersama DAN ruang DTW, per band, tanpa stablecoin, dan PAM. Jendela utama (50 koin) dan robustness (49 koin).

Output: 4_Results/revision_output/out_r1_fairtest_stats.txt + CSV per bagian.
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from common import (CATEGORY, INDICES, KS, LINKAGES, MAIN, OUT, W1, cluster, coin_resample, dtw_matrix, euc_matrix,
                    fmt_summary, grid_advantages, load_panel, resample_indices, summarise)

sys.stdout.reconfigure(encoding="utf-8")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SCHEME = sys.argv[2] if len(sys.argv) > 2 else "half"   # "boot" = bootstrap biasa (uji sensitivitas)
SUF = "" if SCHEME == "half" else "_" + SCHEME
lines = []


def P(s=""):
    print(s); lines.append(s)


def section(title):
    P(); P("=" * 118); P(title); P("=" * 118)


t0 = time.time()
P("REVISI REVIEWER — UJI ADIL DENGAN STATISTIK INFERENSIAL (positif = DTW lebih baik untuk semua indeks)")
P("Baseline = Euclidean pada data z-normalised (identik dengan Pearson(1-r) untuk single/complete/average; lihat Tabel 3).")
if SCHEME == "half":
    P("CI koin: %d setengah-sampel acak koin tanpa pengembalian (m = n // 2), partisi dihitung ulang tiap replikasi;" % B)
    P("CI = estimasi +/- 1,96 x SE delete-d jackknife; 'sign' = porsi replikasi dengan tanda sama.")
else:
    P("CI koin: bootstrap %d kali atas koin (dengan pengembalian), CI persentil." % B)
P("Verdict (ditetapkan sebelum melihat hasil): 'DTW better'/'Baseline better' bila CI koin tidak memuat 0 DAN")
P("Wilcoxon signed-rank atas sel p < 0,05 searah; selain itu 'No significant difference'.")

results = {}
for wname, base in (("MAIN (50 coins)", MAIN), ("ROBUSTNESS (49 coins)", W1)):
    X, R, coins = load_panel(base)
    y = [CATEGORY[c] for c in coins]
    D_dtw, D_euc = dtw_matrix(X), euc_matrix(X)
    cells = [(m, k) for m in LINKAGES for k in KS]

    section("[A] %s — grid utama: 4 linkage x K = 2..6 (20 sel), ruang bersama + ruang DTW" % wname)
    g = grid_advantages(X, D_dtw, D_euc, y, cells)
    bt = coin_resample(X, D_dtw, D_euc, y, cells, B=B, scheme=SCHEME)
    s = summarise(g, bt); s.insert(0, "window", wname); s.insert(1, "test", "main grid")
    P(fmt_summary(s)); results[(wname, "grid")] = s
    gp = g[g.linkage != "ward"]
    sp = summarise(gp, None)
    P("  (cek tanpa Ward, yang secara teori tidak sah untuk matriks DTW: " + "; ".join(
        "%s mean %+.4f, Wilcoxon p %s" % (r.index.split(",")[0], r.mean_adv, "%.3f" % r.wilcoxon_p if pd.notna(r.wilcoxon_p) else "n/a")
        for r in sp.itertuples()) + ")")
    g.to_csv(OUT + "/r1_cells_%s%s.csv" % (wname.split()[0].lower(), SUF), index=False)

    if wname.startswith("MAIN"):
        section("[B] MAIN — per Sakoe-Chiba band (average & complete x K = 2..6 = 10 sel per band)")
        T = X.shape[1]; band_rows = []
        for band, label in [(0.02, "2%"), (0.05, "5%"), (0.10, "10%"), (0.15, "15%"), (0.20, "20%"), (0.30, "30%"), (None, "none")]:
            radius = None if band is None else max(1, int(band * T))
            Db = dtw_matrix(X, radius=radius) if band is not None else dtw_matrix(X, band=None)
            iu = np.triu_indices(len(coins), 1)
            corr = np.corrcoef(Db[iu], D_euc[iu])[0, 1]
            bcells = [(m, k) for m in ("average", "complete") for k in KS]
            gb = grid_advantages(X, Db, D_euc, y, bcells)
            bb = coin_resample(X, Db, D_euc, y, bcells, B=B // 2, scheme=SCHEME)
            sb = summarise(gb, bb)
            for r in sb.itertuples():
                band_rows.append(dict(band=label, radius_days=radius if radius else T, corr_with_euclidean=corr,
                                      index=r.index, mean_adv=r.mean_adv, ci_lo=r.ci_coin_lo, ci_hi=r.ci_coin_hi, sign_stability=r.sign_stability,
                                      wins=r.wins, ties=r.ties, losses=r.losses, wilcoxon_p=r.wilcoxon_p, verdict=r.verdict))
            P("band %-4s radius %3s hari | corr(D_DTW, D_Euc) = %.4f" % (label, radius if radius else "-", corr))
            for r in sb.itertuples():
                P("    %-30s mean %+.4f  CI [%+.4f, %+.4f]  W/T/L %d/%d/%d  p %s  %s" % (
                    r.index, r.mean_adv, r.ci_coin_lo, r.ci_coin_hi, r.wins, r.ties, r.losses,
                    "%.4f" % r.wilcoxon_p if pd.notna(r.wilcoxon_p) else "n/a", r.verdict))
        pd.DataFrame(band_rows).to_csv(OUT + "/r1_bands%s.csv" % SUF, index=False)

        section("[C] MAIN — tanpa lima stablecoin (45 koin), grid 20 sel")
        keep = [i for i, c in enumerate(coins) if CATEGORY[c] != "Stablecoin"]
        Xs, ys = X[keep], [y[i] for i in keep]
        Ds, De = D_dtw[np.ix_(keep, keep)], D_euc[np.ix_(keep, keep)]
        gs = grid_advantages(Xs, Ds, De, ys, cells)
        bs = coin_resample(Xs, Ds, De, ys, cells, B=B, scheme=SCHEME)
        ss = summarise(gs, bs); ss.insert(0, "window", wname); ss.insert(1, "test", "stablecoins removed")
        P(fmt_summary(ss)); results[(wname, "nostable")] = ss
        # nilai terbaik per measure (seperti baris lama "0.110 vs 0.288"), dengan sel tempat ia terjadi
        rows = []
        for m in LINKAGES:
            for k in KS:
                la, lb = cluster(Ds, k, m), cluster(De, k, m)
                if len(set(la)) > 1 and len(set(lb)) > 1:
                    rows.append((m, k, silhouette_score(Xs, la), silhouette_score(Xs, lb)))
        rr = pd.DataFrame(rows, columns=["linkage", "k", "dtw", "base"])
        bd, bb_ = rr.loc[rr.dtw.idxmax()], rr.loc[rr.base.idxmax()]
        P("  nilai terbaik silhouette ruang bersama: DTW %.4f (%s, K=%d) vs baseline %.4f (%s, K=%d)" % (
            bd.dtw, bd.linkage, bd.k, bb_.base, bb_.linkage, bb_.k))

        section("[D] MAIN — k-medoids, PAM 50 restart, K = 2..8 (ARI vs kategori dan silhouette)")
        n = len(coins)

        def pam(D, k, seed):
            rng = np.random.default_rng(seed); nn = D.shape[0]
            med = rng.choice(nn, size=k, replace=False)
            for _ in range(200):
                lab = np.argmin(D[:, med], axis=1); new = med.copy()
                for j in range(k):
                    idx = np.where(lab == j)[0]
                    if len(idx) == 0:
                        new[j] = int(np.argmax(np.min(D[:, med], axis=1))); continue
                    new[j] = idx[int(np.argmin(D[np.ix_(idx, idx)].sum(axis=1)))]
                if set(new) == set(med):
                    med = new; break
                med = new
            lab = np.argmin(D[:, med], axis=1)
            return lab, float(D[np.arange(nn), med[lab]].sum())

        def best_pam(D, k):
            best = None
            for r in range(50):
                lab, cost = pam(D, k, 1000 * k + r)
                if best is None or cost < best[1]:
                    best = (lab, cost)
            return best[0]

        def pam_adv(Xa, Da, Db, ya, ks):
            out = []
            for k in ks:
                la, lb = best_pam(Da, k), best_pam(Db, k)
                ok = len(set(la)) > 1 and len(set(lb)) > 1
                out.append(dict(k=k, ari_cat=adjusted_rand_score(ya, la) - adjusted_rand_score(ya, lb),
                                sil_shared=(silhouette_score(Xa, la) - silhouette_score(Xa, lb)) if ok else np.nan,
                                sil_dtw=(silhouette_score(Da, la, metric="precomputed") - silhouette_score(Da, lb, metric="precomputed")) if ok else np.nan,
                                dbi_shared=np.nan))
            return pd.DataFrame(out)
        kk = list(range(2, 9))
        gpam = pam_adv(X, D_dtw, D_euc, y, kk)
        bpam = []
        pam_sets, pam_m = resample_indices(n, max(10, B // 5), 5, SCHEME)
        for idx in pam_sets:
            gg = pam_adv(X[idx], D_dtw[np.ix_(idx, idx)], D_euc[np.ix_(idx, idx)], [y[i] for i in idx], kk)
            bpam.append(gg[["sil_shared", "sil_dtw", "dbi_shared", "ari_cat"]].mean().to_dict())
        bpam = pd.DataFrame(bpam); bpam.attrs.update(scheme=SCHEME, n=n, m=pam_m)
        sp_ = summarise(gpam.assign(dbi_shared=np.nan), bpam)
        sp_ = sp_[sp_["index"] != "Davies–Bouldin, shared space"]
        sp_.insert(0, "window", wname); sp_.insert(1, "test", "PAM (K = 2..8, %d coin resamples)" % max(10, B // 5))
        P(fmt_summary(sp_)); results[(wname, "pam")] = sp_
        P("  ARI per K (DTW - Euclidean): " + ", ".join("K=%d %+.4f" % (r.k, r.ari_cat) for r in gpam.itertuples()))

pd.concat(results.values()).to_csv(OUT + "/r1_summary%s.csv" % SUF, index=False)
P(); P("selesai dalam %.0f detik" % (time.time() - t0))
open(OUT + "/out_r1_fairtest_stats%s.txt" % SUF, "w", encoding="utf-8").write("\n".join(lines) + "\n")
