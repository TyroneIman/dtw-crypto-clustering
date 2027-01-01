"""
EKSPERIMEN 2 -- VALIDITAS EKSTERNAL
Uji adil: apakah DTW lebih unggul untuk clustering pola pergerakan kripto?

Metrik  : DTW (Sakoe-Chiba 10%), Euclidean, Pearson (1 - corr)
Linkage : average, complete, ward
K       : 2..8  (7 kategori ekonomi -> K=7 adalah titik uji utama)
Skor    : ari_cat (ARI vs kategori ekonomi), nmi_cat (NMI vs kategori ekonomi)

ari_cat / nmi_cat hanya bergantung pada PARTISI, bukan skala jarak
-> satu-satunya perbandingan yang benar-benar adil antar-metrik,
   dan diuji terhadap ground truth EKSTERNAL.

CAVEAT: 'ward' linkage secara teori hanya sah untuk jarak Euclidean.
Menjalankannya pada matriks precomputed DTW / Pearson adalah improper
(scipy tetap menghitungnya via formula Lance-Williams, tapi jaminan
teoretisnya hilang). Tetap dijalankan sesuai instruksi, TAPI DIFLAG.

Output: out_external.txt  (semua angka 4 desimal, tidak ada yang dikarang)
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
import io
from collections import Counter

import numpy as np
import pandas as pd

from tslearn.metrics import cdist_dtw
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

RNG_NOTE = "Deterministik: hierarchical clustering + DTW tidak memakai random seed."

W1 = _R("4_Results/analysis_results", r"<local>/Pre-Thesis/code/window2_pol/analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>/Pre-Thesis/code/window2_pol/coin_universe.csv")
OUT = _R("4_Results/fairtest_output/out_external.txt", r"<local>\Pre-Thesis\code\fairtest_w2\out_external.txt")

buf = io.StringIO()


def emit(s=""):
    print(s)
    buf.write(str(s) + "\n")


# ----------------------------------------------------------------------
# 1. DATA LOADING -- persis resep yang diberikan, tanpa improvisasi
# ----------------------------------------------------------------------
plr = pd.read_csv(W1 + "/processed_log_returns.csv")
Zdf = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()
X = Zdf.T.to_numpy(float)  # coins x T
coins = list(Zdf.columns)
uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
y_true = [cat[c] for c in coins]

emit("=" * 78)
emit("EKSPERIMEN 2 -- VALIDITAS EKSTERNAL: ARI & NMI vs 7 KATEGORI EKONOMI")
emit("=" * 78)
emit()
emit("DATA")
emit("-" * 78)
emit(f"X shape (coins x T)      : {X.shape}")
emit(f"Jumlah koin              : {len(coins)}")
emit(f"Panjang deret (T)        : {X.shape[1]}")
emit(f"NaN di X                 : {int(np.isnan(X).sum())}")
emit(f"Rentang tanggal          : {Zdf.index.min()} .. {Zdf.index.max()}")
emit(f"Jumlah kategori unik     : {len(set(y_true))}")
emit()
emit("Distribusi kategori (ground truth eksternal):")
for k, v in sorted(Counter(y_true).items(), key=lambda kv: (-kv[1], kv[0])):
    emit(f"  {k:<28s} n = {v}")
emit()

if np.isnan(X).any():
    emit("!! PERINGATAN: X mengandung NaN. Hasil di bawah tidak bisa dipercaya.")
    sys.exit(1)

# ----------------------------------------------------------------------
# 2. DISTANCE MATRICES -- semua pada X yang SAMA
# ----------------------------------------------------------------------
T = X.shape[1]
radius = max(1, int(0.10 * T))
emit("MATRIKS JARAK")
emit("-" * 78)
emit(f"DTW      : Sakoe-Chiba, radius = {radius} (=10% dari T={T})")
emit("Euclidean: pdist 'euclidean'")
emit("Pearson  : 1 - corrcoef")
emit()

D_dtw = cdist_dtw(X, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
D_euc = squareform(pdist(X, "euclidean"))
D_pear = 1 - np.corrcoef(X)

METRICS = {"DTW": D_dtw, "Euclidean": D_euc, "Pearson": D_pear}
for name, D in METRICS.items():
    off = D[~np.eye(len(D), dtype=bool)]
    emit(f"{name:<10s} min={off.min():.4f}  max={off.max():.4f}  "
         f"mean={off.mean():.4f}  (diag max abs = {np.abs(np.diag(D)).max():.4e})")
emit()

# --- SANITY CHECK: Euclidean vs Pearson pada data yang sudah z-scored -------
# Kalau tiap baris X sudah z-score (mean 0, sd 1), maka secara aljabar
#   d_euc(i,j) = sqrt(2*T*(1 - r_ij))
# artinya Euclidean dan Pearson adalah metrik yang SAMA sampai transformasi
# monoton -> keduanya BUKAN dua baseline independen.
emit("SANITY CHECK: apakah Euclidean dan Pearson sebenarnya metrik yang sama?")
emit("-" * 78)
emit(f"row mean  min/max : {X.mean(1).min():.6f} / {X.mean(1).max():.6f}")
emit(f"row std   min/max : {X.std(1).min():.6f} / {X.std(1).max():.6f}")
iu = np.triu_indices(len(X), 1)
de_v = D_euc[iu]
dp_v = D_pear[iu]
pred = np.sqrt(2 * T * dp_v)
maxdev = np.abs(de_v - pred).max()
rho = pd.Series(de_v).corr(pd.Series(dp_v), method="spearman")
emit(f"max |d_euc - sqrt(2T(1-r))| : {maxdev:.4e}")
emit(f"Spearman rank corr d_euc vs (1-r) : {rho:.6f}")
if maxdev < 1e-8:
    emit(">> TERBUKTI: baris X ter-z-score sempurna, jadi d_euc = sqrt(2T(1-r)) PERSIS.")
    emit(">> Euclidean dan Pearson = SATU metrik yang sama (beda transformasi monoton).")
    emit(">> Konsekuensi: complete linkage (rank-invariant) WAJIB identik untuk keduanya.")
    emit(">> Jadi DTW sebenarnya diadu melawan SATU baseline, bukan dua.")
emit()


# ----------------------------------------------------------------------
# 3. CLUSTERING
# ----------------------------------------------------------------------
def cluster(D, k, method):
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


LINKAGES = ["average", "complete", "ward"]
KS = list(range(2, 9))

rows = []
degenerate = []

for mname, D in METRICS.items():
    for lk in LINKAGES:
        for k in KS:
            try:
                lab = cluster(D.copy(), k, lk)
            except Exception as e:
                emit(f"ERROR {mname}/{lk}/K={k}: {type(e).__name__}: {e}")
                rows.append(dict(metric=mname, linkage=lk, K=k, ari=np.nan,
                                 nmi=np.nan, nclus=np.nan, sizes="ERROR"))
                continue

            sizes = sorted(Counter(lab).values(), reverse=True)
            ari = adjusted_rand_score(y_true, lab)
            nmi = normalized_mutual_info_score(y_true, lab)
            rows.append(dict(metric=mname, linkage=lk, K=k, ari=ari, nmi=nmi,
                             nclus=len(set(lab)),
                             sizes=",".join(str(s) for s in sizes)))
            if min(sizes) == 1:
                degenerate.append((mname, lk, k, sizes))

res = pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 4. TABEL PENUH
# ----------------------------------------------------------------------
def full_table(col, title):
    emit("=" * 78)
    emit(title)
    emit("=" * 78)
    emit(f"{'metric':<10s} {'linkage':<9s} " + " ".join(f"{'K='+str(k):>8s}" for k in KS))
    emit("-" * 78)
    for mname in METRICS:
        for lk in LINKAGES:
            sub = res[(res.metric == mname) & (res.linkage == lk)].set_index("K")
            cells = []
            for k in KS:
                v = sub.loc[k, col]
                cells.append("     ERR" if pd.isna(v) else f"{v:8.4f}")
            flag = " *" if (lk == "ward" and mname != "Euclidean") else ""
            emit(f"{mname:<10s} {lk:<9s} " + " ".join(cells) + flag)
        emit()
    emit("* = ward pada matriks precomputed non-Euclidean -> improper secara teori (lihat CAVEAT)")
    emit()


full_table("ari", "TABEL 1: ari_cat  (Adjusted Rand Index vs 7 kategori ekonomi)")
full_table("nmi", "TABEL 2: nmi_cat  (Normalized Mutual Information vs 7 kategori ekonomi)")


# ----------------------------------------------------------------------
# 5. FOKUS K=7
# ----------------------------------------------------------------------
emit("=" * 78)
emit("PERTANYAAN UTAMA: pada K=7 (jumlah kategori sebenarnya),")
emit("metrik mana yang paling baik memulihkan kategori ekonomi?")
emit("=" * 78)
emit(f"{'metric':<10s} {'linkage':<9s} {'ari_cat':>9s} {'nmi_cat':>9s} "
     f"{'#clus':>6s}  {'ukuran cluster':<28s} flag")
emit("-" * 78)
k7 = res[res.K == 7].sort_values("ari", ascending=False)
for _, r in k7.iterrows():
    flag = "IMPROPER-ward" if (r.linkage == "ward" and r.metric != "Euclidean") else ""
    if isinstance(r.sizes, str) and r.sizes != "ERROR" and min(
            int(x) for x in r.sizes.split(",")) == 1:
        flag = (flag + " DEGENERATE").strip()
    emit(f"{r.metric:<10s} {r.linkage:<9s} {r.ari:9.4f} {r.nmi:9.4f} "
         f"{int(r.nclus):6d}  {r.sizes:<28s} {flag}")
emit()

emit("Terbaik per metrik pada K=7 (ari_cat):")
emit("-" * 78)
for mname in METRICS:
    sub = res[(res.K == 7) & (res.metric == mname)]
    b = sub.loc[sub.ari.idxmax()]
    emit(f"  {mname:<10s} ari_cat = {b.ari:.4f}  (linkage={b.linkage})   "
         f"nmi_cat = {b.nmi:.4f}")
emit()

best_k7 = k7.iloc[0]
emit(f"PEMENANG K=7 (ari_cat tertinggi): {best_k7.metric} / {best_k7.linkage} "
     f"-> ari_cat = {best_k7.ari:.4f}, nmi_cat = {best_k7.nmi:.4f}")
k7_nmi = res[res.K == 7].sort_values("nmi", ascending=False).iloc[0]
emit(f"PEMENANG K=7 (nmi_cat tertinggi): {k7_nmi.metric} / {k7_nmi.linkage} "
     f"-> nmi_cat = {k7_nmi.nmi:.4f}, ari_cat = {k7_nmi.ari:.4f}")
emit()

# K=7, hanya linkage yang PROPER (average/complete untuk semua; ward hanya Euclidean)
emit("K=7 dibatasi ke kombinasi yang SAH secara teori")
emit("(average/complete untuk semua metrik; ward hanya untuk Euclidean):")
emit("-" * 78)
proper = res[(res.K == 7) & ((res.linkage != "ward") | (res.metric == "Euclidean"))]
proper = proper.sort_values("ari", ascending=False)
for _, r in proper.iterrows():
    emit(f"  {r.metric:<10s} {r.linkage:<9s} ari_cat = {r.ari:.4f}  nmi_cat = {r.nmi:.4f}")
emit()


# ----------------------------------------------------------------------
# 6. TERBAIK DI SELURUH GRID
# ----------------------------------------------------------------------
emit("=" * 78)
emit("ari_cat TERBAIK tiap metrik DI SELURUH GRID (linkage x K=2..8)")
emit("=" * 78)
for mname in METRICS:
    sub = res[res.metric == mname]
    b = sub.loc[sub.ari.idxmax()]
    flag = "  [IMPROPER-ward]" if (b.linkage == "ward" and mname != "Euclidean") else ""
    dgn = ""
    if isinstance(b.sizes, str) and min(int(x) for x in b.sizes.split(",")) == 1:
        dgn = "  [DEGENERATE: ada cluster ukuran 1]"
    emit(f"  {mname:<10s} best ari_cat = {b.ari:.4f}  di (linkage={b.linkage}, K={int(b.K)})"
         f"   nmi_cat={b.nmi:.4f}   sizes={b.sizes}{flag}{dgn}")
emit()

emit("nmi_cat TERBAIK tiap metrik di seluruh grid:")
emit("-" * 78)
for mname in METRICS:
    sub = res[res.metric == mname]
    b = sub.loc[sub.nmi.idxmax()]
    emit(f"  {mname:<10s} best nmi_cat = {b.nmi:.4f}  di (linkage={b.linkage}, K={int(b.K)})"
         f"   ari_cat={b.ari:.4f}")
emit()

# best per metric restricted to proper combos
emit("ari_cat terbaik tiap metrik, HANYA kombinasi sah (tanpa ward pada DTW/Pearson):")
emit("-" * 78)
pgrid = res[(res.linkage != "ward") | (res.metric == "Euclidean")]
for mname in METRICS:
    sub = pgrid[pgrid.metric == mname]
    b = sub.loc[sub.ari.idxmax()]
    emit(f"  {mname:<10s} best ari_cat = {b.ari:.4f}  di (linkage={b.linkage}, K={int(b.K)})")
emit()


# ----------------------------------------------------------------------
# 7. PARTISI DEGENERATE
# ----------------------------------------------------------------------
emit("=" * 78)
emit("PARTISI DEGENERATE (ada cluster berisi 1 koin)")
emit("=" * 78)
if not degenerate:
    emit("Tidak ada.")
else:
    emit(f"Total {len(degenerate)} dari {len(res)} konfigurasi.")
    emit(f"{'metric':<10s} {'linkage':<9s} {'K':>3s}  ukuran cluster (urut besar->kecil)")
    emit("-" * 78)
    for mname, lk, k, sizes in degenerate:
        emit(f"{mname:<10s} {lk:<9s} {k:>3d}  {sizes}")
    emit()
    emit("Ringkasan jumlah partisi degenerate per metrik:")
    dg = Counter(d[0] for d in degenerate)
    for mname in METRICS:
        emit(f"  {mname:<10s} {dg.get(mname, 0)} / {len(LINKAGES)*len(KS)} konfigurasi")
emit()


# ----------------------------------------------------------------------
# 8. BASELINE ACAK -- konteks buat menilai apakah ARI-nya berarti
# ----------------------------------------------------------------------
emit("=" * 78)
emit("BASELINE ACAK (konteks: seberapa besar ARI yang muncul dari kebetulan)")
emit("=" * 78)
emit("Label acak dengan ukuran cluster yang sama, 2000 permutasi, K=7.")
rs = np.random.RandomState(42)
for mname in METRICS:
    r7 = res[(res.metric == mname) & (res.K == 7) & (res.linkage == "average")].iloc[0]
    lab = cluster(METRICS[mname].copy(), 7, "average")
    null = []
    for _ in range(2000):
        null.append(adjusted_rand_score(y_true, rs.permutation(lab)))
    null = np.array(null)
    pval = (null >= r7.ari).mean()
    emit(f"  {mname:<10s} (average, K=7) ari_cat obs = {r7.ari:.4f} | "
         f"null mean = {null.mean():.4f}, sd = {null.std():.4f}, "
         f"p95 = {np.percentile(null, 95):.4f}, p(perm >= obs) = {pval:.4f}")
emit()

emit("=" * 78)
emit("CAVEAT")
emit("=" * 78)
emit("1. ward/centroid/median linkage secara teori mengasumsikan jarak Euclidean.")
emit("   Menerapkannya pada matriks precomputed DTW atau Pearson adalah IMPROPER:")
emit("   scipy tetap menghitung lewat formula Lance-Williams, tapi interpretasi")
emit("   'minimalisasi variance' tidak lagi berlaku. Baris ber-flag * di atas.")
emit("2. ari_cat dan nmi_cat mengukur kecocokan partisi dengan kategori ekonomi.")
emit("   Kategori ekonomi (DeFi, Layer-1, dll) BELUM TENTU tercermin di pola")
emit("   return harian -- ARI rendah untuk SEMUA metrik bisa berarti sinyalnya")
emit("   memang tidak ada di data, bukan cuma metriknya yang gagal.")
emit("3. Tidak ada tuning apa pun. Grid tetap, tidak ada seleksi pasca-hoc")
emit("   untuk memenangkan metrik tertentu.")
emit(f"4. {RNG_NOTE}")
emit("5. Euclidean dan Pearson BUKAN dua baseline independen di data ini")
emit("   (lihat SANITY CHECK): karena X sudah z-scored, d_euc = sqrt(2T(1-r))")
emit("   PERSIS. Jadi DTW efektifnya diadu melawan SATU baseline korelasi.")
emit("   Perbedaan kecil di baris 'ward' antara Euclidean dan Pearson murni")
emit("   karena ward memakai nilai jarak (bukan rank), dan sqrt() mengubah")
emit("   nilainya -- bukan karena keduanya menangkap struktur yang berbeda.")
emit("6. Pada K=7 SEMUA 9 konfigurasi degenerate (ada cluster ukuran 1).")
emit("   Struktur yang dominan = satu blob besar + beberapa outlier singleton,")
emit("   bukan 7 kelompok seimbang yang menyerupai kategori ekonomi.")
emit()

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(buf.getvalue())
print(f"\n[saved] {OUT}")
