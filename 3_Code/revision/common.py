# -*- coding: utf-8 -*-
"""Fungsi bersama untuk analisis revisi (respons reviewer ICoDiT 2026, 30 Okt 2026).

Prosedur clustering, indeks, dan backtest SAMA dengan paper (4_crypto_dtw_pipeline.py dan fairtest/exp_*.py);
yang ditambahkan hanya statistik inferensial yang diminta reviewer:
  - selisih berpasangan DTW vs baseline per sel (linkage, K), dengan tanda "positif = DTW lebih baik" untuk semua indeks
  - 95% CI atas KOIN dari setengah-sampel acak tanpa pengembalian (partisi dihitung ulang tiap replikasi) ->
    ketidakpastian sampel; plus 95% CI bootstrap atas sel dan uji Wilcoxon signed-rank atas sel (diminta reviewer #1)
  - evaluasi di dua ruang: ruang fitur bersama (Euclidean) DAN ruang DTW (diminta reviewer #1, poin 3)
Kriteria verdict ditetapkan SEBELUM melihat hasil (reviewer #1, poin 5):
  "DTW better" / "Baseline better" bila 95% CI koin tidak memuat 0 DAN Wilcoxon p < 0,05 searah;
  selain itu "No significant difference".

Kenapa setengah-sampel, bukan bootstrap biasa (30 Okt, setelah run B = 1000 pertama): bootstrap dengan pengembalian
membuat koin kembar berjarak nol yang selalu digabung paling awal oleh setiap linkage, sehingga partisi DTW dan baseline
saling mendekat dan distribusi selisih bergeser ke nol (estimasi titik sampai jatuh di tepi CI-nya sendiri). Setengah-
sampel tanpa pengembalian (m = n // 2) tidak punya koin kembar; varians antar-setengah-sampel adalah estimator varians
delete-d jackknife dengan d = n - m (untuk statistik linear setara bootstrap), jadi CI = estimasi +/- 1,96 SE dengan
SE = sqrt(m / d) x SD. Hasil bootstrap biasa disimpan sebagai uji sensitivitas (sensitivity_bootstrap_with_replacement/).

Forecasting: akurasi koin-koin TIDAK independen (pasar bergerak bersama) dan 50 titik uji berurutan dengan horizon 7 hari
saling tumpang tindih, jadi selisih hit dirata-rata atas koin PER TANGGAL UJI lalu diuji dengan moving-block bootstrap
(blok 7 hari) dan uji Diebold-Mariano termodifikasi (Harvey-Leybourne-Newbold, h = 7). Uji per koin tetap dicetak.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import t as t_dist, wilcoxon
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from tslearn.metrics import cdist_dtw

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
MAIN = os.path.join(FT, "4_Results", "analysis_results")
W1 = os.path.join(FT, "6_Robustness_W1", "analysis_results")
UNI = os.path.join(FT, "2_Dataset", "coin_universe.csv")
OUT = os.path.join(FT, "4_Results", "revision_output")
os.makedirs(OUT, exist_ok=True)
LINKAGES = ["average", "complete", "ward", "single"]
KS = [2, 3, 4, 5, 6]
INDICES = [("sil_shared", "Silhouette, shared space"), ("sil_dtw", "Silhouette, DTW space"),
           ("dbi_shared", "Davies–Bouldin, shared space"), ("ari_cat", "External ARI vs categories")]
CATEGORY = pd.read_csv(UNI).set_index("coin_id")["category"].to_dict()


def load_panel(base):
    """Panel dari output pipeline: Z (koin x T, z-normalised), R (koin x T, log-return mentah), daftar koin."""
    plr = pd.read_csv(os.path.join(base, "processed_log_returns.csv"))
    Z = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()
    R = plr.pivot(index="date", columns="coin_id", values="log_return").sort_index()
    coins = list(Z.columns)
    return Z[coins].T.to_numpy(float), R[coins].T.to_numpy(float), coins


def dtw_matrix(X, band=0.10, radius=None):
    T = X.shape[1]
    if radius is None:
        radius = None if band is None else max(2, int(band * T))
    if radius is None:
        return cdist_dtw(X[:, :, None])
    return cdist_dtw(X[:, :, None], global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)


def euc_matrix(X):
    return squareform(pdist(X, "euclidean"))


def cluster(D, k, method):
    return fcluster(linkage(squareform(D, checks=False), method=method), k, "maxclust")


def indices(lab, X, D_dtw, y):
    if len(set(lab)) < 2:
        return dict(sil_shared=np.nan, sil_dtw=np.nan, dbi_shared=np.nan, ari_cat=np.nan)
    return dict(sil_shared=silhouette_score(X, lab, metric="euclidean"),
                sil_dtw=silhouette_score(D_dtw, lab, metric="precomputed"),
                dbi_shared=davies_bouldin_score(X, lab),
                ari_cat=adjusted_rand_score(y, lab))


def advantage(a, b):
    """Selisih 'DTW lebih baik' (positif = DTW lebih baik) untuk tiap indeks; a = DTW, b = baseline."""
    return dict(sil_shared=a["sil_shared"] - b["sil_shared"], sil_dtw=a["sil_dtw"] - b["sil_dtw"],
                dbi_shared=b["dbi_shared"] - a["dbi_shared"], ari_cat=a["ari_cat"] - b["ari_cat"])


def grid_advantages(X, D_dtw, D_base, y, cells):
    """Selisih per sel pada sampel penuh (DTW vs baseline, partisi masing-masing dari matriksnya sendiri)."""
    rows = []
    for method, k in cells:
        la, lb = cluster(D_dtw, k, method), cluster(D_base, k, method)
        rows.append(dict(linkage=method, k=k, **advantage(indices(la, X, D_dtw, y), indices(lb, X, D_dtw, y))))
    return pd.DataFrame(rows)


def resample_indices(n, B, seed, scheme="half"):
    """Indeks koin per replikasi: "half" = setengah-sampel tanpa pengembalian (utama), "boot" = bootstrap biasa."""
    rng = np.random.default_rng(seed)
    if scheme == "half":
        return [rng.choice(n, n // 2, replace=False) for _ in range(B)], n // 2
    return [rng.integers(0, n, n) for _ in range(B)], n


def coin_resample(X, D_dtw, D_base, y, cells, B=1000, seed=20261030, scheme="half"):
    """Resampling atas koin: ulangi clustering & indeks pada tiap replikasi, rata-rata selisih atas sel."""
    y = np.asarray(y); out = []
    sets, m = resample_indices(X.shape[0], B, seed, scheme)
    for idx in sets:
        Xb, Da, Db, yb = X[idx], D_dtw[np.ix_(idx, idx)], D_base[np.ix_(idx, idx)], y[idx]
        g = grid_advantages(Xb, Da, Db, yb, cells)
        out.append(g[[c for c, _ in INDICES]].mean(skipna=True).to_dict())
    df = pd.DataFrame(out)
    df.attrs.update(scheme=scheme, n=X.shape[0], m=m)
    return df


def coin_ci(est, v, attrs):
    """95% CI dari replikasi koin: setengah-sampel -> est +/- 1,96 x sqrt(m/d) x SD (delete-d jackknife);
    bootstrap biasa -> persentil."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    if attrs.get("scheme") == "half":
        n, m = attrs["n"], attrs["m"]
        se = np.sqrt(m / (n - m)) * np.std(v, ddof=1)
        return est - 1.96 * se, est + 1.96 * se
    return tuple(np.percentile(v, [2.5, 97.5]))


def summarise(cell_df, rs_df, B_cell=10000, seed=7):
    """Ringkasan per indeks: mean selisih atas sel, CI koin, CI bootstrap-sel, Wilcoxon, verdict, dan
    sign_stability = porsi replikasi koin yang tandanya sama dengan estimasi sampel penuh."""
    rng = np.random.default_rng(seed); rows = []
    for col, label in INDICES:
        d = cell_df[col].dropna().to_numpy()
        mean = float(np.mean(d)) if len(d) else np.nan
        if rs_df is not None and col in rs_df and rs_df[col].notna().sum() > 1:
            lo, hi = coin_ci(mean, rs_df[col], rs_df.attrs)
            v = rs_df[col].dropna().to_numpy()
            stab = float(np.mean(np.sign(v) == np.sign(mean)))
        else:
            lo, hi, stab = np.nan, np.nan, np.nan
        cb = [np.mean(rng.choice(d, len(d))) for _ in range(B_cell)] if len(d) else [np.nan]
        clo, chi = np.percentile(cb, [2.5, 97.5])
        nz = d[np.abs(d) > 1e-12]
        p = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
        wins = int((d > 1e-12).sum()); losses = int((d < -1e-12).sum()); ties = len(d) - wins - losses
        if lo > 0 and p < 0.05 and mean > 0:
            verdict = "DTW better"
        elif hi < 0 and p < 0.05 and mean < 0:
            verdict = "Baseline better"
        else:
            verdict = "No significant difference"
        rows.append(dict(index=label, n_cells=len(d), wins=wins, ties=ties, losses=losses, mean_adv=mean,
                         ci_coin_lo=lo, ci_coin_hi=hi, sign_stability=stab, ci_cell_lo=clo, ci_cell_hi=chi,
                         wilcoxon_p=p, verdict=verdict))
    return pd.DataFrame(rows)


def fmt_summary(df):
    lines = ["%-32s %4s %10s %8s  %-21s %6s  %-21s %9s  %s" % ("index", "n", "W/T/L", "mean", "95% CI (coins)", "sign",
                                                               "95% CI (cells)", "Wilcoxon", "verdict")]
    for r in df.itertuples():
        lines.append("%-32s %4d %10s %+8.4f  [%+.4f, %+.4f]  %5.1f%%  [%+.4f, %+.4f]  %9s  %s" % (
            r.index, r.n_cells, "%d/%d/%d" % (r.wins, r.ties, r.losses), r.mean_adv, r.ci_coin_lo, r.ci_coin_hi,
            100 * r.sign_stability, r.ci_cell_lo, r.ci_cell_hi,
            ("%.4f" % r.wilcoxon_p) if pd.notna(r.wilcoxon_p) else "n/a", r.verdict))
    return "\n".join(lines)


# ---------------------------------------------------------------- forecasting (backtest kausal yang sama dengan paper)
Q, H, K_NN, TRIALS = 30, 7, 5, 50


def _dtw1(a, b, radius):
    """DTW univariat dengan pita Sakoe-Chiba (sama dengan _dtw_distance_numba di pipeline)."""
    n = len(a); m = len(b); INF = np.inf
    D = np.full((n + 1, m + 1), INF); D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - radius), min(m, i + radius)
        for j in range(j0, j1 + 1):
            c = (a[i - 1] - b[j - 1]) ** 2
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return np.sqrt(D[n, m])


try:
    from numba import njit
    _dtw1 = njit(cache=True)(_dtw1)
except Exception:
    pass


def backtest_coin(raw, z, trials=TRIALS):
    """Akurasi arah 7 hari untuk satu koin pada 50 titik uji terakhir yang SAMA dengan paper.
    Prediktor: DTW-NN (paper), Euclidean-NN, persistence (momentum 7 hari), causal majority (mayoritas arah 7-hari di masa
    lalu), AR(1) dengan drift (OLS kausal); NIR = selalu kelas mayoritas DI TEST SET (patokan hindsight paper)."""
    T = len(z); ends = list(range(Q * 2 + H, T - H))[-trials:]
    rad = max(2, int(0.10 * Q))
    hits = {k: [] for k in ("dtw_nn", "euc_nn", "persistence", "causal_majority", "ar1")}
    actuals = []
    for qe in ends:
        qs = qe - Q; query = z[qs:qe]
        cand = []
        for st in range(0, qs - H - Q + 1, Q):
            en = st + Q
            if en + H <= qs:
                cand.append((_dtw1(query, z[st:en], rad), np.sqrt(np.sum((query - z[st:en]) ** 2)), np.sum(raw[en:en + H])))
        if len(cand) < K_NN:
            continue
        actual = np.sum(raw[qe:qe + H]); actuals.append(actual)
        c = np.array(cand)
        pred = {"dtw_nn": np.mean(c[np.argsort(c[:, 0], kind="stable")[:K_NN], 2]),
                "euc_nn": np.mean(c[np.argsort(c[:, 1], kind="stable")[:K_NN], 2]),
                "persistence": np.sum(raw[qe - H:qe])}
        past = [np.sum(raw[e:e + H]) for e in range(0, qe - H + 1)]
        pred["causal_majority"] = 1.0 if np.mean(np.sign(past)) >= 0 else -1.0
        x0, x1 = raw[:qe - 1], raw[1:qe]
        A = np.vstack([np.ones_like(x0), x0]).T
        a, b = np.linalg.lstsq(A, x1, rcond=None)[0]
        f, s = raw[qe - 1], 0.0
        for _ in range(H):
            f = a + b * f; s += f
        pred["ar1"] = s
        for kk, v in pred.items():
            hits[kk].append(int(np.sign(v) == np.sign(actual) or (v == 0 and actual == 0)))
    actuals = np.array(actuals)
    out = {k: float(np.mean(v)) for k, v in hits.items()}
    out["frac_down"] = float(np.mean(actuals < 0))
    out["frac_up"] = float(np.mean(actuals > 0))
    out["n_trials"] = len(actuals)
    out["_hits"] = {k: np.array(v) for k, v in hits.items()}
    out["_actual"] = actuals
    return out


def add_nir(acc):
    """NIR = akurasi 'selalu menebak kelas mayoritas' test set jendela itu (gabungan semua koin), seperti di paper:
    jendela turun -> always-DOWN (paper: 59,9% / 64,0%); jendela naik -> always-UP (hit hanya bila return 7 hari > 0,
    aturan hit yang sama dengan prediktor lain)."""
    majority_down = acc["frac_down"].mean() >= acc["frac_up"].mean()
    acc["nir"] = acc["frac_down"] if majority_down else acc["frac_up"]
    acc.attrs["nir_class"] = "DOWN" if majority_down else "UP"
    return acc


def backtest_panel(R, X, coins):
    """Backtest semua koin -> (acc: akurasi per koin, hits: {prediktor: matriks hit koin x titik uji}, termasuk NIR).
    Titik uji = 50 tanggal terakhir yang sama untuk semua koin (panel bertanggal bersama)."""
    res = [backtest_coin(R[i], X[i]) for i in range(len(coins))]
    assert len({r["n_trials"] for r in res}) == 1, "jumlah titik uji berbeda antar koin"
    acc = pd.DataFrame([dict(coin_id=c, **{k: v for k, v in r.items() if not k.startswith("_")})
                        for c, r in zip(coins, res)])
    acc = add_nir(acc)
    hits = {k: np.vstack([r["_hits"][k] for r in res]) for k in res[0]["_hits"]}
    actual = np.vstack([r["_actual"] for r in res])
    hits["nir"] = (actual < 0).astype(int) if acc.attrs["nir_class"] == "DOWN" else (actual > 0).astype(int)
    return acc, hits


def long_run_var(d, h=H):
    """Varians long-run deret d: autokovarians lag 0..h-1 (rektangular, seperti DM), Bartlett bila tak positif."""
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    g = [np.sum(e[k:] * e[:n - k]) / n for k in range(h)]
    V = g[0] + 2 * sum(g[1:])
    if V <= 0:
        V = g[0] + 2 * sum((1 - k / h) * g[k] for k in range(1, h))
    return float(V)


def dm_test(d, h=H):
    """Uji Diebold-Mariano termodifikasi (Harvey, Leybourne & Newbold 1997) untuk rata-rata deret selisih d (per tanggal
    uji), horizon h: varians long-run (long_run_var), koreksi sampel kecil, distribusi t dengan n - 1 derajat bebas."""
    d = np.asarray(d, float); n = len(d)
    if np.allclose(d, d.mean()):
        return (0.0, 1.0) if np.isclose(d.mean(), 0) else (np.inf * np.sign(d.mean()), 0.0)
    stat = d.mean() / np.sqrt(long_run_var(d, h) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * t_dist.sf(abs(stat), df=n - 1))


def block_bootstrap_mean(d, B=10000, block=H, seed=11):
    """Moving-block bootstrap rata-rata deret d (blok = horizon 7 hari) -> 95% CI persentil."""
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(B, -1)[:, :n]
    return tuple(np.percentile(d[idx].mean(axis=1), [2.5, 97.5]))


def paired_forecast_summary(acc, hits, ref="dtw_nn", B=10000, seed=11):
    """Selisih akurasi (ref - pembanding). Inferensi UTAMA per tanggal uji: d_t = rata-rata selisih hit atas koin pada
    tanggal t (menyerap ketergantungan antar koin), lalu moving-block bootstrap (CI) + DM termodifikasi (p).
    Verdict: CI tidak memuat 0 DAN p_DM < 0,05. Pembanding per koin (bootstrap koin + Wilcoxon) ikut dicatat."""
    rng = np.random.default_rng(seed); rows = []
    for col in [c for c in ("euc_nn", "persistence", "causal_majority", "ar1", "nir") if c in acc]:
        d_coin = (acc[ref] - acc[col]).to_numpy()
        d_t = (hits[ref] - hits[col]).mean(axis=0)
        mean = float(d_t.mean())
        lo, hi = block_bootstrap_mean(d_t, B=B, seed=seed)
        dm, p = dm_test(d_t)
        bs = [np.mean(rng.choice(d_coin, len(d_coin))) for _ in range(B)]
        clo, chi = np.percentile(bs, [2.5, 97.5])
        nz = d_coin[np.abs(d_coin) > 1e-12]
        pw = float(wilcoxon(nz).pvalue) if len(nz) >= 5 else np.nan
        verdict = ("DTW-NN better" if lo > 0 and p < 0.05 and mean > 0 else
                   "Baseline better" if hi < 0 and p < 0.05 and mean < 0 else "No significant difference")
        rows.append(dict(baseline=col, baseline_acc=float(acc[col].mean()), dtw_acc=float(acc[ref].mean()),
                         mean_diff=mean, ci_lo=lo, ci_hi=hi, dm_stat=dm, dm_p=p, verdict=verdict,
                         coin_ci_lo=clo, coin_ci_hi=chi, wilcoxon_p=pw))
    return pd.DataFrame(rows)
