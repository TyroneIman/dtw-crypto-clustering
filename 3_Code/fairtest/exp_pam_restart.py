# -*- coding: utf-8 -*-
"""LUBANG TERAKHIR: k-medoids dgn multi-restart PAM (50 restart, best-cost).
Sinyal pro-DTW terkuat di studi = k-medoids ARI yang init-sensitive.
Uji yang adil: tiap metrik optimasi cost-nya sendiri lewat 50 restart seeded,
lalu partisi best-cost dinilai pakai indeks partition-comparable (ari_cat).
"""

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

import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

A = _R("4_Results/analysis_results", r"<local>\Pre-Thesis\code\window2_pol\analysis_results")
U = _R("2_Dataset/coin_universe.csv", r"<local>\Pre-Thesis\code\window2_pol\coin_universe.csv")

# ---- load distance matrices yang sudah dihitung pipeline (hindari recompute) ----
def load_D(name):
    df = pd.read_csv(f"{A}/distance_matrix_{name}.csv", index_col=0)
    return df.index.tolist(), df.to_numpy(float)

coins, D_dtw = load_D("DTW")
c2, D_euc = load_D("Euclidean")
c3, D_pear = load_D("Pearson_1_minus_r")
assert coins == c2 == c3, "urutan koin beda antar matriks!"
uni = pd.read_csv(U).set_index("coin_id")
y = [uni.loc[c, "category"] for c in coins]
n = len(coins)

plr = pd.read_csv(f"{A}/processed_log_returns.csv")
X = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()[coins].T.to_numpy(float)
print(f"n={n} koin | T={X.shape[1]} | kategori={len(set(y))}")

def pam(D, k, seed):
    rng = np.random.default_rng(seed)
    med = rng.choice(n, size=k, replace=False)
    for _ in range(200):
        lab = np.argmin(D[:, med], axis=1)
        new = med.copy()
        for j in range(k):
            idx = np.where(lab == j)[0]
            if len(idx) == 0:
                far = int(np.argmax(np.min(D[:, med], axis=1)))
                new[j] = far
                continue
            sub = D[np.ix_(idx, idx)]
            new[j] = idx[int(np.argmin(sub.sum(axis=1)))]
        if set(new) == set(med):
            med = new
            break
        med = new
    lab = np.argmin(D[:, med], axis=1)
    cost = float(D[np.arange(n), med[lab]].sum())
    return lab, cost

RESTARTS = 50
print(f"\nPAM alternating, {RESTARTS} restart seeded per (metrik, K); partisi = best-cost.")
print(f"{'K':>2} | {'DTW ari':>8} {'sizes':<20} | {'Euc ari':>8} {'sizes':<20} | {'Pear ari':>8} {'sizes':<20} | menang")
print("-" * 118)
wins = {"DTW": 0, "Euclidean": 0, "Pearson": 0, "seri": 0}
rows = []
for k in range(2, 9):
    res = {}
    for name, D in (("DTW", D_dtw), ("Euclidean", D_euc), ("Pearson", D_pear)):
        best = None
        for r in range(RESTARTS):
            lab, cost = pam(D, k, seed=1000 * k + r)
            if best is None or cost < best[1]:
                best = (lab, cost)
        lab = best[0]
        ari = adjusted_rand_score(y, lab)
        sizes = sorted(np.bincount(lab).tolist(), reverse=True)
        sil_c = silhouette_score(X, lab, metric="euclidean") if len(set(lab)) > 1 else float("nan")
        res[name] = dict(ari=ari, sizes=sizes, sil=sil_c)
    a = {m: res[m]["ari"] for m in res}
    top = max(a, key=a.get)
    margin = a[top] - sorted(a.values())[-2]
    winner = top if margin > 1e-9 else "seri"
    wins[winner if winner in wins else "seri"] += 1
    rows.append((k, res, winner))
    f = lambda m: f"{res[m]['ari']:8.4f} {str(res[m]['sizes']):<20}"
    print(f"{k:>2} | {f('DTW')} | {f('Euclidean')} | {f('Pearson')} | {winner}")

print("\nsil_common (ruang bersama) pada partisi best-cost:")
for k, res, _ in rows:
    print(f"  K={k}: DTW={res['DTW']['sil']:.4f}  Euc={res['Euclidean']['sil']:.4f}  Pear={res['Pearson']['sil']:.4f}")

print(f"\nKemenangan ari_cat lintas K=2..8: {wins}")
print("Catatan metode: alternating-PAM (Voronoi) best-of-50-restart; cost dioptimalkan di matriks jarak")
print("masing-masing metrik (adil), penilaian lintas-metrik hanya lewat indeks berbasis partisi.")
