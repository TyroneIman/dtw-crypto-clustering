"""
EKSPERIMEN 5 - K-MEDOIDS + YARDSTICK BERSAMA
Fair test: apakah DTW benar-benar unggul untuk clustering pola pergerakan kripto?

(a) k-medoids deterministik (alternating / Voronoi iteration, no RNG) pada 3 matriks jarak, K=2..6
(b) Bukti formal yardstick: satu partisi -> sil_own beda antar metrik, sil_common identik

Deterministik penuh: TIDAK ada random seed / RNG dipakai sama sekali.
Output -> out_kmedoids.txt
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

import sys
import io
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

OUT_PATH = _R("4_Results/fairtest_output/out_kmedoids.txt", r"<local>\Pre-Thesis\code\fairtest_w2\out_kmedoids.txt")

_buf = io.StringIO()


def say(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    _buf.write(line + "\n")


# ----------------------------------------------------------------------
# DATA LOADING  (recipe verbatim)
# ----------------------------------------------------------------------
W1 = _R("4_Results/analysis_results", r"<local>/Pre-Thesis/code/window2_pol/analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>/Pre-Thesis/code/window2_pol/coin_universe.csv")

plr = pd.read_csv(W1 + "/processed_log_returns.csv")
Zdf = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()  # T x coins
X = Zdf.T.to_numpy(float)  # coins x T  -> (n_coins, 364)
coins = list(Zdf.columns)
uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
y_true = [cat[c] for c in coins]  # 7 economic categories

say("=" * 78)
say("EKSPERIMEN 5 - K-MEDOIDS + YARDSTICK BERSAMA")
say("=" * 78)
say("")
say("DATA")
say("-" * 78)
say(f"X shape                 : {X.shape}   (coins x T)")
say(f"n coins                 : {len(coins)}")
say(f"NaN in X                : {int(np.isnan(X).sum())}")
say(f"kategori ekonomi unik   : {len(set(y_true))}  -> {sorted(set(y_true))}")
sizes_cat = pd.Series(y_true).value_counts().sort_index()
say("distribusi kategori     : " + ", ".join(f"{k}={v}" for k, v in sizes_cat.items()))
say("")

# ----------------------------------------------------------------------
# DISTANCE MATRICES (all on the SAME X)
# ----------------------------------------------------------------------
T = X.shape[1]
radius = max(1, int(0.10 * T))
say(f"Sakoe-Chiba radius      : {radius}  (10% dari T={T})")
say("Menghitung D_dtw ... (bisa makan waktu)")

D_dtw = cdist_dtw(X, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
D_euc = squareform(pdist(X, "euclidean"))
D_pear = 1 - np.corrcoef(X)

MATS = {"dtw": D_dtw, "euclidean": D_euc, "pearson": D_pear}

say("")
say("SKALA MATRIKS JARAK (inilah sebab sil_own tidak sebanding antar metrik)")
say("-" * 78)
say(f"{'matrix':<12}{'min':>10}{'mean':>12}{'max':>12}{'std':>12}")
for name, D in MATS.items():
    Ds = (D + D.T) / 2
    np.fill_diagonal(Ds, 0)
    off = Ds[~np.eye(len(Ds), dtype=bool)]
    say(f"{name:<12}{off.min():>10.4f}{off.mean():>12.4f}{off.max():>12.4f}{off.std():>12.4f}")
say("")


# ----------------------------------------------------------------------
# K-MEDOIDS  -- deterministik, TANPA random sama sekali
# ----------------------------------------------------------------------
def kmedoids(D, k, init="first-k", max_iter=300):
    """Alternating (Voronoi-iteration) k-medoids. Fully deterministic.

    init='first-k'  : medoid awal = k titik pertama menurut urutan indeks (0..k-1)
    init='det++'    : k-medoids++ deterministik (tanpa RNG):
                      medoid pertama = titik dengan total jarak terkecil,
                      berikutnya = titik dengan jarak-terdekat-ke-medoid TERBESAR
                      (farthest-point / maximin). Tie-break = indeks terkecil.
    Semua argmin/argmax memakai np.argmin/np.argmax -> tie-break ke indeks terkecil.
    """
    D = (D + D.T) / 2.0
    D = D.copy()
    np.fill_diagonal(D, 0.0)
    n = D.shape[0]
    if k > n:
        raise ValueError("k > n")

    if init == "first-k":
        medoids = list(range(k))
    elif init == "det++":
        medoids = [int(np.argmin(D.sum(axis=1)))]
        while len(medoids) < k:
            dmin = D[:, medoids].min(axis=1)
            dmin[medoids] = -np.inf
            medoids.append(int(np.argmax(dmin)))
    else:
        raise ValueError("init tidak dikenal")

    medoids = list(medoids)
    for _ in range(max_iter):
        # assign: setiap titik -> medoid terdekat (tie -> medoid urutan pertama)
        labels = np.argmin(D[:, medoids], axis=1)
        # update: medoid baru = titik dalam cluster yang meminimalkan Sum jarak intra-cluster
        new_medoids = []
        for j in range(k):
            idx = np.where(labels == j)[0]
            if len(idx) == 0:
                # cluster kosong: pertahankan medoid lama (deterministik, tidak random-restart)
                new_medoids.append(medoids[j])
                continue
            sub = D[np.ix_(idx, idx)]
            new_medoids.append(int(idx[int(np.argmin(sub.sum(axis=1)))]))
        if sorted(new_medoids) == sorted(medoids):
            medoids = new_medoids
            break
        medoids = new_medoids

    labels = np.argmin(D[:, medoids], axis=1)
    cost = float(D[np.arange(n), [medoids[l] for l in labels]].sum())
    return labels + 1, medoids, cost  # label 1..k biar konsisten dgn fcluster


# hierarchical (untuk bagian b, sesuai resep)
def cluster(D, k, method):
    D = (D + D.T) / 2
    D = D.copy()
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


# ----------------------------------------------------------------------
# THE FOUR INDICES
# ----------------------------------------------------------------------
def four_indices(D, lab):
    """sil_own (metrik sendiri), sil_common (X euclidean), dbi_common (X), ari_cat."""
    n_lab = len(set(lab))
    if n_lab < 2:
        return np.nan, np.nan, np.nan, adjusted_rand_score(y_true, lab)
    Ds = (D + D.T) / 2
    Ds = Ds.copy()
    np.fill_diagonal(Ds, 0)
    Ds[Ds < 0] = 0.0  # pearson bisa sedikit <0; silhouette precomputed menolak negatif
    s_own = silhouette_score(Ds, lab, metric="precomputed")
    s_com = silhouette_score(X, lab, metric="euclidean")
    dbi = davies_bouldin_score(X, lab)
    ari = adjusted_rand_score(y_true, lab)
    return s_own, s_com, dbi, ari


def sizes_str(lab):
    vc = pd.Series(lab).value_counts().sort_index()
    return "[" + ", ".join(str(int(v)) for v in vc.values) + "]"


def has_singleton(lab):
    vc = pd.Series(lab).value_counts()
    return bool((vc == 1).any()), int((vc == 1).sum())


# ======================================================================
# BAGIAN (a) : K-MEDOIDS K=2..6 pada 3 matriks jarak
# ======================================================================
say("=" * 78)
say("BAGIAN (a)  K-MEDOIDS DETERMINISTIK  (alternating, init = k titik pertama)")
say("=" * 78)
say("Tanpa RNG sama sekali. Init IDENTIK untuk ketiga metrik -> perbandingan adil.")
say("")

rows = []
for init_mode in ["first-k", "det++"]:
    say("")
    say("#" * 78)
    say(f"# INIT = {init_mode}")
    say("#" * 78)
    say("")
    say(
        f"{'metric':<11}{'K':>3}  {'sil_own':>9}{'sil_common':>12}{'dbi_common':>12}"
        f"{'ari_cat':>10}  {'cost':>10}  {'sizes':<28}{'flag'}"
    )
    say("-" * 110)
    for name, D in MATS.items():
        for k in range(2, 7):
            lab, medoids, cost = kmedoids(D, k, init=init_mode)
            s_own, s_com, dbi, ari = four_indices(D, lab)
            n_eff = len(set(lab))
            sing, n_sing = has_singleton(lab)
            flags = []
            if n_eff < k:
                flags.append(f"DEGENERATE:{n_eff}/{k}cl")
            if sing:
                flags.append(f"SINGLETON x{n_sing}")
            fl = " ".join(flags)
            say(
                f"{name:<11}{k:>3}  {s_own:>9.4f}{s_com:>12.4f}{dbi:>12.4f}"
                f"{ari:>10.4f}  {cost:>10.2f}  {sizes_str(lab):<28}{fl}"
            )
            rows.append(
                dict(
                    init=init_mode,
                    metric=name,
                    K=k,
                    sil_own=s_own,
                    sil_common=s_com,
                    dbi_common=dbi,
                    ari_cat=ari,
                    cost=cost,
                    n_eff=n_eff,
                    sizes=sizes_str(lab),
                    singletons=n_sing,
                )
            )
        say("")

res = pd.DataFrame(rows)

# ---- ringkasan pemenang, per yardstick BERSAMA ----
say("=" * 78)
say("RINGKASAN (a) - siapa menang menurut YARDSTICK BERSAMA?")
say("=" * 78)
for init_mode in ["first-k", "det++"]:
    sub = res[res.init == init_mode]
    say("")
    say(f"init = {init_mode}")
    say("-" * 78)
    for k in range(2, 7):
        s = sub[sub.K == k]
        b_com = s.loc[s.sil_common.idxmax()]
        b_dbi = s.loc[s.dbi_common.idxmin()]
        b_ari = s.loc[s.ari_cat.idxmax()]
        b_own = s.loc[s.sil_own.idxmax()]
        say(
            f"K={k}  sil_own_terbaik={b_own.metric:<10}({b_own.sil_own:.4f})   "
            f"sil_common_terbaik={b_com.metric:<10}({b_com.sil_common:.4f})   "
            f"dbi_common_terbaik={b_dbi.metric:<10}({b_dbi.dbi_common:.4f})   "
            f"ari_terbaik={b_ari.metric:<10}({b_ari.ari_cat:.4f})"
        )
    say("")
    say("  Jumlah kemenangan (K=2..6, 5 kesempatan tiap indeks):")
    for idx_name, col, better in [
        ("sil_own   (TIDAK SEBANDING)", "sil_own", "max"),
        ("sil_common(sebanding)", "sil_common", "max"),
        ("dbi_common(sebanding)", "dbi_common", "min"),
        ("ari_cat   (sebanding+eksternal)", "ari_cat", "max"),
    ]:
        wins = {m: 0 for m in MATS}
        for k in range(2, 7):
            s = sub[sub.K == k]
            w = s.loc[s[col].idxmax()] if better == "max" else s.loc[s[col].idxmin()]
            wins[w.metric] += 1
        say(
            f"    {idx_name:<34}"
            + "  ".join(f"{m}={wins[m]}" for m in MATS)
        )

# ======================================================================
# BAGIAN (b) : BUKTI FORMAL YARDSTICK
# ======================================================================
say("")
say("=" * 78)
say("BAGIAN (b)  BUKTI FORMAL: sil_own mengukur SKALA JARAK, bukan kualitas partisi")
say("=" * 78)
say("")
say("Metode: ambil SATU partisi tetap, hitung silhouette-nya pada 3 matriks jarak")
say("berbeda + pada ruang fitur bersama X. Partisi TIDAK berubah sama sekali.")
say("")


def prove(lab, judul):
    Dd = D_dtw.copy()
    De = D_euc.copy()
    Dp = D_pear.copy()
    for M in (Dd, De, Dp):
        np.fill_diagonal(M, 0)
    Dd = (Dd + Dd.T) / 2
    De = (De + De.T) / 2
    Dp = (Dp + Dp.T) / 2
    Dp[Dp < 0] = 0.0

    s_dtw = silhouette_score(Dd, lab, metric="precomputed")
    s_euc = silhouette_score(De, lab, metric="precomputed")
    s_pear = silhouette_score(Dp, lab, metric="precomputed")
    s_common = silhouette_score(X, lab, metric="euclidean")

    say("-" * 78)
    say(f"PARTISI: {judul}")
    say(f"  ukuran cluster        : {sizes_str(lab)}   (n_cluster={len(set(lab))})")
    sing, n_sing = has_singleton(lab)
    if sing:
        say(f"  !! DEGENERATE         : ada {n_sing} cluster berukuran 1")
    say("")
    say("  Partisi yang SAMA PERSIS, dinilai dengan 4 cara:")
    say(f"    silhouette_score(D_dtw , lab, 'precomputed')  = {s_dtw:>9.4f}   <- sil_own DTW")
    say(f"    silhouette_score(D_euc , lab, 'precomputed')  = {s_euc:>9.4f}   <- sil_own Euclidean")
    say(f"    silhouette_score(D_pear, lab, 'precomputed')  = {s_pear:>9.4f}   <- sil_own Pearson")
    say(f"    silhouette_score(X     , lab, 'euclidean'  )  = {s_common:>9.4f}   <- YARDSTICK BERSAMA")
    say("")
    say(f"  rentang 3 sil_own      : {min(s_dtw, s_euc, s_pear):.4f} .. {max(s_dtw, s_euc, s_pear):.4f}"
        f"   (selisih = {max(s_dtw, s_euc, s_pear) - min(s_dtw, s_euc, s_pear):.4f})")
    say(f"  |sil_own_euc - sil_common| = {abs(s_euc - s_common):.10f}"
        f"   -> {'IDENTIK (sanity check LULUS)' if abs(s_euc - s_common) < 1e-9 else 'BEDA (?!)'}")
    say("")
    return s_dtw, s_euc, s_pear, s_common


# partisi utama yang diminta: DTW average linkage K=2
lab_dtw_avg_k2 = cluster(D_dtw, 2, "average")
p1 = prove(lab_dtw_avg_k2, "DTW average linkage, K=2  (partisi yang diminta soal)")

# partisi pembanding tambahan: dua partisi lain, untuk menunjukkan efeknya konsisten
lab_euc_avg_k2 = cluster(D_euc, 2, "average")
p2 = prove(lab_euc_avg_k2, "Euclidean average linkage, K=2  (pembanding)")

lab_km_dtw_k3 = kmedoids(D_dtw, 3, init="first-k")[0]
p3 = prove(lab_km_dtw_k3, "k-medoids DTW, K=3  (pembanding)")

# partisi yang JELAS lebih buruk secara struktural, tapi sil_own DTW-nya bisa tinggi?
say("-" * 78)
say("TABEL RANGKUMAN BUKTI (b)")
say("-" * 78)
say(f"{'partisi':<34}{'sil_own':>9}{'sil_own':>10}{'sil_own':>10}{'sil_common':>12}")
say(f"{'':<34}{'(D_dtw)':>9}{'(D_euc)':>10}{'(D_pear)':>10}{'(X, euclid)':>12}")
for nm, p in [
    ("DTW average K=2", p1),
    ("Euclidean average K=2", p2),
    ("k-medoids DTW K=3", p3),
]:
    say(f"{nm:<34}{p[0]:>9.4f}{p[1]:>10.4f}{p[2]:>10.4f}{p[3]:>12.4f}")
say("")
say("BACA TABEL INI SECARA HORIZONTAL:")
say("  Satu baris = SATU partisi yang tidak berubah. Tiga kolom pertama toh berbeda")
say("  jauh. Kalau angka-angka itu benar mengukur 'kualitas partisi', mereka harus")
say("  sama - partisinya kan sama. Mereka berbeda karena yang mereka ukur adalah")
say("  bentuk/skala matriks jaraknya, BUKAN kualitas pengelompokannya.")
say("  Konsekuensi: membandingkan sil_own DTW vs sil_own Euclidean untuk menyimpulkan")
say("  'DTW lebih baik' adalah kesimpulan yang TIDAK SAH.")
say("")

# ---- CAVEAT PENTING soal yardstick itu sendiri ----
say("-" * 78)
say("CAVEAT JUJUR TENTANG YARDSTICK BERSAMA ITU SENDIRI")
say("-" * 78)
say("  silhouette_score(D_euc, lab, 'precomputed') == silhouette_score(X, lab, 'euclidean')")
say("  secara identik (dibuktikan numerik di atas, selisih ~0). Artinya: yardstick")
say("  bersama sil_common SECARA DEFINISI adalah sil_own milik Euclidean.")
say("  Jadi sil_common/dbi_common CONDONG ke metode Euclidean - metode itu dinilai")
say("  dengan penggaris buatannya sendiri. Ini harus diakui, bukan disembunyikan.")
say("  -> Karena itu ari_cat (validitas EKSTERNAL vs 7 kategori ekonomi) adalah")
say("     indeks yang paling netral di sini: ia tidak memihak metrik mana pun.")
say("")

# ======================================================================
# VERDICT
# ======================================================================
say("=" * 78)
say("VERDICT (a) - APAKAH DTW MENANG?")
say("=" * 78)
say("")
for init_mode in ["first-k", "det++"]:
    sub = res[res.init == init_mode]
    say(f"init = {init_mode}")
    for col, better, lbl in [
        ("sil_common", "max", "sil_common"),
        ("dbi_common", "min", "dbi_common"),
        ("ari_cat", "max", "ari_cat"),
    ]:
        d = sub[sub.metric == "dtw"].set_index("K")[col]
        e = sub[sub.metric == "euclidean"].set_index("K")[col]
        p = sub[sub.metric == "pearson"].set_index("K")[col]
        if better == "max":
            beat_e = int((d > e).sum())
            beat_p = int((d > p).sum())
        else:
            beat_e = int((d < e).sum())
            beat_p = int((d < p).sum())
        say(f"  {lbl:<12} DTW mengalahkan Euclidean di {beat_e}/5 nilai K ; "
            f"mengalahkan Pearson di {beat_p}/5 nilai K")
    say("")

# best ari overall
best_ari = res.loc[res.ari_cat.idxmax()]
say(f"ARI tertinggi keseluruhan : {best_ari.ari_cat:.4f}  "
    f"({best_ari.metric}, K={int(best_ari.K)}, init={best_ari.init})")
say(f"ARI DTW terbaik           : {res[res.metric=='dtw'].ari_cat.max():.4f}")
say(f"ARI Euclidean terbaik     : {res[res.metric=='euclidean'].ari_cat.max():.4f}")
say(f"ARI Pearson terbaik       : {res[res.metric=='pearson'].ari_cat.max():.4f}")
say("(ARI = 0 berarti partisi tidak lebih informatif dari tebakan acak terhadap kategori)")
say("")

say("CATATAN METODOLOGIS / CAVEAT")
say("-" * 78)
say("  1. ward/centroid/median linkage TIDAK dipakai di eksperimen ini. k-medoids")
say("     bekerja langsung pada matriks jarak dan sah untuk metrik non-Euclidean,")
say("     jadi keberatan teoretis 'ward pada matriks precomputed non-Euclidean itu")
say("     tidak sah' TIDAK berlaku di sini. Di bagian (b) dipakai AVERAGE linkage,")
say("     yang juga sah untuk matriks jarak sembarang.")
say("  2. Sepenuhnya deterministik: tidak ada RNG. Init medoid = k indeks pertama")
say("     (dan sebagai uji ketahanan, k-medoids++ deterministik/maximin). Keduanya")
say("     dilaporkan apa adanya.")
say("  3. Init IDENTIK untuk ketiga metrik -> tidak ada metrik yang di-tuning.")
say("  4. D_pear = 1 - corr bukan metrik sejati (tidak memenuhi pertidaksamaan")
say("     segitiga); nilai negatif kecil di-clip ke 0 agar silhouette precomputed")
say("     mau menerimanya. Dilaporkan sebagai baseline apa adanya.")
say("  5. sil_common bias ke Euclidean (lihat caveat di bagian b). ari_cat netral.")
say("")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write(_buf.getvalue())
print(f"\n[saved] {OUT_PATH}")
