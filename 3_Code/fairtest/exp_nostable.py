"""
EKSPERIMEN 3 — BUANG STABLECOIN
================================
Hipotesis kritis: baseline linier (Euclidean/Pearson) "menang" HANYA karena
mereka memisahkan stablecoin — struktur TRIVIAL (volatilitas ~0).
Pertanyaan sesungguhnya: di antara koin VOLATIL, metrik mana yang menemukan
struktur bermakna?

Buang 5 stablecoin (dai, usd-coin, tether, true-usd, frax) -> koin volatil (45 di jendela utama 50 koin).
Hitung ULANG ketiga matriks jarak pada subset itu.
3 metrik x 3 linkage x K=2..6 -> sil_own, sil_common, dbi_common, ari_cat.

HONESTY-FIRST: tidak ada tuning untuk membuat DTW menang.
Output: out_nostable.txt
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


import os
import sys
import numpy as np
import pandas as pd

from tslearn.metrics import cdist_dtw
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

# --------------------------------------------------------------------------
# PATHS
# --------------------------------------------------------------------------
W1 = _R("4_Results/analysis_results", r"<local>/Pre-Thesis/code/window2_pol/analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>/Pre-Thesis/code/window2_pol/coin_universe.csv")

OUTDIR = _R("4_Results/fairtest_output", r"<local>\Pre-Thesis\code\fairtest_w2")
OUTFILE = os.path.join(OUTDIR, "out_nostable.txt")
os.makedirs(OUTDIR, exist_ok=True)

STABLES = ["dai", "usd-coin", "tether", "true-usd", "frax"]

_lines = []


def emit(s=""):
    print(s)
    _lines.append(s)


# --------------------------------------------------------------------------
# DATA LOADING — exactly the prescribed recipe
# --------------------------------------------------------------------------
plr = pd.read_csv(W1 + "/processed_log_returns.csv")
Zdf = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()
X_full = Zdf.T.to_numpy(float)  # coins x T
coins_full = list(Zdf.columns)
N_FULL = len(coins_full)
N_SUB = sum(1 for c in coins_full if c not in STABLES)
uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
y_full = [cat[c] for c in coins_full]

emit("=" * 78)
emit(f"EKSPERIMEN 3 — BUANG STABLECOIN ({N_SUB} koin volatil)")
emit("=" * 78)
emit()
emit("[DATA]")
emit(f"  X_full shape ({N_FULL} x 364 expected) : {X_full.shape}")
emit(f"  NaN in X_full                    : {int(np.isnan(X_full).sum())}")

# --------------------------------------------------------------------------
# SUBSET: buang stablecoin
# --------------------------------------------------------------------------
missing = [s for s in STABLES if s not in coins_full]
if missing:
    emit(f"  !! WARNING stablecoin tidak ditemukan di data: {missing}")

keep_mask = np.array([c not in STABLES for c in coins_full])
X = X_full[keep_mask, :]
coins = [c for c in coins_full if c not in STABLES]
y_true = [cat[c] for c in coins]

emit(f"  Stablecoin dibuang               : {sorted(set(STABLES) & set(coins_full))}")
emit(f"  X subset shape ({N_SUB} x 364 expected): {X.shape}")
emit()

# sanity: z-normalized per coin? (X sudah z-normalized per koin, subset baris aman)
emit("[SANITY — X sudah z-normalized per koin, subset baris tidak mengubahnya]")
emit(f"  mean per-coin: min={X.mean(1).min():+.4f}  max={X.mean(1).max():+.4f}")
emit(f"  std  per-coin: min={X.std(1).min():.4f}  max={X.std(1).max():.4f}")
emit()

# kategori tersisa
cats_full = pd.Series(y_full).value_counts().sort_index()
cats_sub = pd.Series(y_true).value_counts().sort_index()
emit("[KATEGORI EKONOMI]")
emit(f"  {N_FULL} koin -> {len(cats_full)} kategori:")
for k, v in cats_full.items():
    emit(f"      {k:<28s} {v:>3d}")
emit(f"  {N_SUB} koin -> {len(cats_sub)} kategori:")
for k, v in cats_sub.items():
    emit(f"      {k:<28s} {v:>3d}")
emit()

# --------------------------------------------------------------------------
# DISTANCE MATRICES — recomputed from scratch on the 44-coin subset
# --------------------------------------------------------------------------
T = X.shape[1]
radius = max(1, int(0.10 * T))
emit(f"[DISTANCE MATRICES — dihitung ULANG pada subset {N_SUB} koin]")
emit(f"  T = {T}, sakoe_chiba_radius = {radius}")

D_dtw = cdist_dtw(X, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
D_euc = squareform(pdist(X, "euclidean"))
D_pear = 1 - np.corrcoef(X)

for nm, D in [("DTW", D_dtw), ("Euclidean", D_euc), ("Pearson", D_pear)]:
    off = D[~np.eye(D.shape[0], dtype=bool)]
    emit(
        f"  {nm:<10s} shape={D.shape}  offdiag: min={off.min():.4f} "
        f"max={off.max():.4f} mean={off.mean():.4f}"
    )
emit()

METRICS = {"DTW": D_dtw, "Euclidean": D_euc, "Pearson": D_pear}
LINKAGES = ["average", "complete", "ward"]
KS = [2, 3, 4, 5, 6]


def cluster(D, k, method):
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


# --------------------------------------------------------------------------
# RUN GRID
# --------------------------------------------------------------------------
rows = []
for mname, D in METRICS.items():
    for method in LINKAGES:
        for k in KS:
            lab = cluster(D.copy(), k, method)
            sizes = np.bincount(lab)[1:]
            k_eff = len(np.unique(lab))

            if k_eff < 2:
                rows.append(
                    dict(
                        metric=mname, linkage=method, k=k, k_eff=k_eff,
                        sil_own=np.nan, sil_common=np.nan, dbi_common=np.nan,
                        ari_cat=np.nan, sizes=sizes.tolist(),
                        degenerate=True, singletons=int((sizes == 1).sum()),
                        max_frac=float(sizes.max() / sizes.sum()),
                    )
                )
                continue

            sil_own = silhouette_score(
                (D + D.T) / 2 - np.diag(np.diag((D + D.T) / 2)), lab,
                metric="precomputed",
            )
            sil_common = silhouette_score(X, lab, metric="euclidean")
            dbi_common = davies_bouldin_score(X, lab)
            ari_cat = adjusted_rand_score(y_true, lab)

            rows.append(
                dict(
                    metric=mname, linkage=method, k=k, k_eff=k_eff,
                    sil_own=sil_own, sil_common=sil_common,
                    dbi_common=dbi_common, ari_cat=ari_cat,
                    sizes=sizes.tolist(),
                    degenerate=bool((sizes == 1).any()),
                    singletons=int((sizes == 1).sum()),
                    max_frac=float(sizes.max() / sizes.sum()),
                )
            )

res = pd.DataFrame(rows)

# --------------------------------------------------------------------------
# TABEL UTAMA
# --------------------------------------------------------------------------
emit("=" * 78)
emit(f"TABEL PENUH — 3 metrik x 3 linkage x K=2..6 ({N_SUB} koin volatil)")
emit("=" * 78)
emit(
    "  sil_own    = silhouette pada matriks jarak metrik SENDIRI "
    "(TIDAK comparable antar-metrik)"
)
emit("  sil_common = silhouette partisi yang SAMA pada X bersama (COMPARABLE)")
emit("  dbi_common = Davies-Bouldin pada X bersama (COMPARABLE, lebih kecil lebih baik)")
emit("  ari_cat    = ARI vs 6 kategori ekonomi tersisa (COMPARABLE + validitas EKSTERNAL)")
emit()
hdr = (
    f"{'metric':<10s} {'linkage':<9s} {'K':>2s} {'sil_own':>9s} {'sil_common':>11s} "
    f"{'dbi_common':>11s} {'ari_cat':>9s}  {'sizes':<26s} {'flag'}"
)
emit(hdr)
emit("-" * len(hdr))
for mname in METRICS:
    for method in LINKAGES:
        sub = res[(res.metric == mname) & (res.linkage == method)]
        for _, r in sub.iterrows():
            flag = []
            if r.degenerate:
                flag.append(f"DEGEN({r.singletons} singleton)")
            if r.max_frac >= 0.90:
                flag.append(f"DOMINANT {r.max_frac*100:.0f}%")
            if method == "ward" and mname in ("DTW", "Pearson"):
                flag.append("ward-improper")
            sz = str(r.sizes)
            if len(sz) > 26:
                sz = sz[:23] + "..."
            emit(
                f"{r.metric:<10s} {r.linkage:<9s} {int(r.k):>2d} "
                f"{r.sil_own:>9.4f} {r.sil_common:>11.4f} {r.dbi_common:>11.4f} "
                f"{r.ari_cat:>9.4f}  {sz:<26s} {'; '.join(flag)}"
            )
        emit()

# --------------------------------------------------------------------------
# HEAD-TO-HEAD pada metrik COMPARABLE
# --------------------------------------------------------------------------
emit("=" * 78)
emit("HEAD-TO-HEAD — hanya konfigurasi NON-DEGENERATE, indeks COMPARABLE")
emit("=" * 78)
emit()

nd = res[(~res.degenerate) & (res.k_eff >= 2)]

emit("[A] Terbaik per metrik (semua linkage & K, non-degenerate)")
emit(
    f"{'metric':<10s} {'best sil_common':>16s} {'cfg':<18s} "
    f"{'best dbi_common':>16s} {'cfg':<18s} {'best ari_cat':>13s} {'cfg':<18s}"
)
emit("-" * 118)
for mname in METRICS:
    s = nd[nd.metric == mname]
    if len(s) == 0:
        emit(f"{mname:<10s} (tidak ada konfigurasi non-degenerate)")
        continue
    b1 = s.loc[s.sil_common.idxmax()]
    b2 = s.loc[s.dbi_common.idxmin()]
    b3 = s.loc[s.ari_cat.idxmax()]
    emit(
        f"{mname:<10s} {b1.sil_common:>16.4f} {b1.linkage+'/K='+str(int(b1.k)):<18s} "
        f"{b2.dbi_common:>16.4f} {b2.linkage+'/K='+str(int(b2.k)):<18s} "
        f"{b3.ari_cat:>13.4f} {b3.linkage+'/K='+str(int(b3.k)):<18s}"
    )
emit()

emit("[B] Perbandingan berpasangan pada (linkage, K) yang IDENTIK")
emit("    Untuk tiap sel, metrik mana yang menang pada tiap indeks comparable?")
emit()
emit(
    f"{'linkage':<9s} {'K':>2s} | "
    f"{'sil_common (DTW/Euc/Pear)':<34s} {'win':<10s} | "
    f"{'ari_cat (DTW/Euc/Pear)':<34s} {'win':<10s}"
)
emit("-" * 106)
wins_sil = {m: 0 for m in METRICS}
wins_ari = {m: 0 for m in METRICS}
wins_dbi = {m: 0 for m in METRICS}
cells = 0
for method in LINKAGES:
    for k in KS:
        sub = res[(res.linkage == method) & (res.k == k)]
        sub = sub[(~sub.degenerate) & (sub.k_eff >= 2)]
        if len(sub) < 2:
            continue
        cells += 1
        sc = {r.metric: r.sil_common for _, r in sub.iterrows()}
        ac = {r.metric: r.ari_cat for _, r in sub.iterrows()}
        dc = {r.metric: r.dbi_common for _, r in sub.iterrows()}
        w_s = max(sc, key=sc.get)
        w_a = max(ac, key=ac.get)
        w_d = min(dc, key=dc.get)
        wins_sil[w_s] += 1
        wins_ari[w_a] += 1
        wins_dbi[w_d] += 1
        f_s = "/".join(f"{sc.get(m, float('nan')):.4f}" for m in METRICS)
        f_a = "/".join(f"{ac.get(m, float('nan')):.4f}" for m in METRICS)
        emit(
            f"{method:<9s} {k:>2d} | {f_s:<34s} {w_s:<10s} | {f_a:<34s} {w_a:<10s}"
        )
emit()
emit(f"  Total sel berpasangan yang valid: {cells}")
emit(f"  Kemenangan sil_common : " + ", ".join(f"{m}={v}" for m, v in wins_sil.items()))
emit(f"  Kemenangan dbi_common : " + ", ".join(f"{m}={v}" for m, v in wins_dbi.items()))
emit(f"  Kemenangan ari_cat    : " + ", ".join(f"{m}={v}" for m, v in wins_ari.items()))
emit()

# --------------------------------------------------------------------------
# DEGENERACY AUDIT
# --------------------------------------------------------------------------
emit("=" * 78)
emit("AUDIT DEGENERASI")
emit("=" * 78)
tot = len(res)
emit(f"  Total konfigurasi          : {tot}")
emit(f"  Punya cluster ukuran 1     : {int(res.degenerate.sum())} / {tot}")
emit(f"  Cluster dominan >=90% data : {int((res.max_frac >= 0.90).sum())} / {tot}")
emit()
emit("  Per metrik:")
for mname in METRICS:
    s = res[res.metric == mname]
    emit(
        f"    {mname:<10s} degenerate {int(s.degenerate.sum()):>2d}/{len(s)}   "
        f"dominant>=90% {int((s.max_frac >= 0.90).sum()):>2d}/{len(s)}   "
        f"rata-rata #singleton {s.singletons.mean():.2f}"
    )
emit()

# --------------------------------------------------------------------------
# ARI: fokus struktur ekonomi
# --------------------------------------------------------------------------
emit("=" * 78)
emit("ARI vs KATEGORI EKONOMI — ringkasan (validitas eksternal)")
emit("=" * 78)
piv = res.pivot_table(index=["metric", "linkage"], columns="k", values="ari_cat")
emit(piv.round(4).to_string())
emit()
emit("  Rata-rata ari_cat per metrik (semua linkage & K):")
for mname in METRICS:
    s = res[res.metric == mname]
    emit(
        f"    {mname:<10s} mean={s.ari_cat.mean():+.4f}  "
        f"max={s.ari_cat.max():+.4f}  min={s.ari_cat.min():+.4f}"
    )
emit()

# --------------------------------------------------------------------------
# BANDINGKAN DENGAN 49 KOIN (rerun identik pada X_full)
# --------------------------------------------------------------------------
emit("=" * 78)
emit(f"PEMBANDING — hasil {N_FULL} KOIN (dengan stablecoin), grid identik")
emit("=" * 78)
T_f = X_full.shape[1]
rad_f = max(1, int(0.10 * T_f))
Df_dtw = cdist_dtw(X_full, global_constraint="sakoe_chiba", sakoe_chiba_radius=rad_f)
Df_euc = squareform(pdist(X_full, "euclidean"))
Df_pear = 1 - np.corrcoef(X_full)
METRICS_F = {"DTW": Df_dtw, "Euclidean": Df_euc, "Pearson": Df_pear}

rows_f = []
for mname, D in METRICS_F.items():
    for method in LINKAGES:
        for k in KS:
            lab = cluster(D.copy(), k, method)
            sizes = np.bincount(lab)[1:]
            if len(np.unique(lab)) < 2:
                continue
            Ds = (D + D.T) / 2
            Ds = Ds - np.diag(np.diag(Ds))
            rows_f.append(
                dict(
                    metric=mname, linkage=method, k=k,
                    sil_own=silhouette_score(Ds, lab, metric="precomputed"),
                    sil_common=silhouette_score(X_full, lab, metric="euclidean"),
                    dbi_common=davies_bouldin_score(X_full, lab),
                    ari_cat=adjusted_rand_score(y_full, lab),
                    degenerate=bool((sizes == 1).any()),
                    max_frac=float(sizes.max() / sizes.sum()),
                )
            )
res_f = pd.DataFrame(rows_f)

emit(f"  Terbaik per metrik, {N_FULL} koin (non-degenerate saja):")
nd_f = res_f[~res_f.degenerate]
emit(
    f"{'metric':<10s} {'best sil_common':>16s} {'cfg':<16s} "
    f"{'best ari_cat':>13s} {'cfg':<16s}"
)
emit("-" * 78)
for mname in METRICS_F:
    s = nd_f[nd_f.metric == mname]
    if len(s) == 0:
        emit(f"{mname:<10s} (semua konfigurasi degenerate)")
        continue
    b1 = s.loc[s.sil_common.idxmax()]
    b3 = s.loc[s.ari_cat.idxmax()]
    emit(
        f"{mname:<10s} {b1.sil_common:>16.4f} {b1.linkage+'/K='+str(int(b1.k)):<16s} "
        f"{b3.ari_cat:>13.4f} {b3.linkage+'/K='+str(int(b3.k)):<16s}"
    )
emit()

emit(f"  DELTA ({N_SUB} koin volatil) - ({N_FULL} koin) pada BEST sil_common & BEST ari_cat:")
emit(f"{'metric':<10s} {'sil_common %d' % N_FULL:>13s} {'sil_common %d' % N_SUB:>13s} {'delta':>9s} "
     f"{'ari %d' % N_FULL:>9s} {'ari %d' % N_SUB:>9s} {'delta':>9s}")
emit("-" * 78)
for mname in METRICS:
    s44 = nd[nd.metric == mname]
    s49 = nd_f[nd_f.metric == mname]
    if len(s44) == 0 or len(s49) == 0:
        emit(f"{mname:<10s} (tidak dapat dibandingkan — konfigurasi degenerate)")
        continue
    a = s49.sil_common.max()
    b = s44.sil_common.max()
    c = s49.ari_cat.max()
    d = s44.ari_cat.max()
    emit(
        f"{mname:<10s} {a:>13.4f} {b:>13.4f} {b-a:>+9.4f} "
        f"{c:>9.4f} {d:>9.4f} {d-c:>+9.4f}"
    )
emit()
emit(f"  CATATAN: sil_common {N_FULL}-koin vs {N_SUB}-koin dihitung pada X yang BERBEDA")
emit(f"  ({N_FULL} baris vs {N_SUB} baris), jadi delta-nya indikatif, bukan uji formal.")
emit("  Yang benar-benar apple-to-apple adalah perbandingan ANTAR-METRIK")
emit("  di dalam masing-masing universe.")
emit()

# --------------------------------------------------------------------------
# CAVEATS
# --------------------------------------------------------------------------
emit("=" * 78)
emit("CAVEAT")
emit("=" * 78)
emit("  1. ward/centroid/median linkage secara teoretis HANYA sah pada jarak")
emit("     Euclidean. Menjalankannya pada matriks precomputed DTW atau Pearson")
emit("     (1 - corr) adalah IMPROPER — scipy tetap menghitungnya, tapi kriteria")
emit("     minimum-variance-nya kehilangan makna. Baris tersebut DIBERI FLAG")
emit("     'ward-improper' di tabel dan tidak dipakai sebagai bukti utama.")
emit("  2. sil_own TIDAK boleh dibandingkan antar-metrik: skalanya beda")
emit("     (DTW punya rentang jarak sendiri). Hanya sil_common / dbi_common /")
emit("     ari_cat yang comparable karena hanya bergantung pada PARTISI.")
emit("  3. sil_common & dbi_common dihitung pada X Euclidean bersama. Ini secara")
emit("     struktural menguntungkan partisi yang memang Euclidean-friendly.")
emit("     Karena itu ari_cat (eksternal, bebas geometri) diberi bobot penting.")
emit("  4. Kategori ekonomi adalah label ekonomi, bukan ground-truth ko-pergerakan.")
emit("     ARI rendah untuk SEMUA metrik = kategori memang tidak tercermin di")
emit("     korelasi harian, bukan kegagalan satu metrik saja.")
emit("  5. Sakoe-Chiba radius 10% x T tetap sama seperti spesifikasi; tidak ada")
emit("     tuning radius untuk menguntungkan DTW.")
emit()

with open(OUTFILE, "w", encoding="utf-8") as f:
    f.write("\n".join(_lines) + "\n")

print(f"\n[saved] {OUTFILE}")
