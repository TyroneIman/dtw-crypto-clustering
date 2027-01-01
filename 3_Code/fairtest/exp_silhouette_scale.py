# -*- coding: utf-8 -*-
"""Uji numerik: silhouette invarian terhadap skala jarak, dan partisi yang sama dinilai berbeda di D_euc vs D_pear.

Mendukung kalimat paper (Sect. 4.3): "s = (b - a)/max(a, b) is scale-invariant, which we also confirmed numerically
over six orders of magnitude" dan "0.332 on its own matrix ... 0.523 on the Pearson matrix".
Output: 4_Results/fairtest_output/out_silhouette_scale.txt
"""
import os
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(FT, "4_Results", "analysis_results")
OUT = os.path.join(FT, "4_Results", "fairtest_output", "out_silhouette_scale.txt")
lines = []
def say(s=""):
    print(s); lines.append(s)

def load(name):
    m = pd.read_csv(os.path.join(RES, name), index_col=0)
    m = m.loc[m.index, m.index]
    return m.to_numpy(float), list(m.index)

D_euc, ids = load("distance_matrix_Euclidean.csv")
D_pear, ids_p = load("distance_matrix_Pearson_1_minus_r.csv")
assert ids == ids_p, "urutan koin kedua matriks berbeda"
np.fill_diagonal(D_euc, 0); np.fill_diagonal(D_pear, 0)

Z = linkage(squareform((D_euc + D_euc.T) / 2, checks=False), method="average")
lab = fcluster(Z, t=3, criterion="maxclust")
say("Partisi tetap: Euclidean average linkage, K=3 | ukuran cluster %s" % sorted(np.bincount(lab)[1:].tolist(), reverse=True))
s_euc = silhouette_score(D_euc, lab, metric="precomputed")
s_pear = silhouette_score(D_pear, lab, metric="precomputed")
say("silhouette partisi yang SAMA pada D_euc  = %.4f" % s_euc)
say("silhouette partisi yang SAMA pada D_pear = %.4f" % s_pear)
say()
say("Uji invariansi skala: silhouette(c * D_euc) untuk c = 1e-3 ... 1e3 (enam orde besaran)")
vals = []
for e in range(-3, 4):
    c = 10.0 ** e
    v = silhouette_score(c * D_euc, lab, metric="precomputed"); vals.append(v)
    say("  c = 1e%+d  ->  silhouette = %.12f" % (e, v))
say("selisih maksimum terhadap c = 1: %.3e" % max(abs(v - s_euc) for v in vals))
say("KESIMPULAN: silhouette tidak berubah oleh skala (invarian); selisih 0.332 vs 0.523 bukan efek skala.")
open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("->", OUT)
