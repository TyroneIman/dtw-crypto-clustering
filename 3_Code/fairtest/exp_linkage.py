"""
EXPERIMENT 1 — Does average linkage handicap DTW?

Full grid: 3 metrics (DTW, Euclidean, Pearson) x 4 linkages (average, complete, ward, single) x K=2..6.
Per cell: cluster sizes, sil_own, sil_common, dbi_common, ari_cat.

Honesty rules:
 - No tuning to make DTW win.
 - Degenerate partitions (singleton clusters) are flagged.
 - ward on a non-Euclidean precomputed matrix is theoretically improper -> flagged.

Output: out_linkage.txt (same folder)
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

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out_linkage.txt")

# ----------------------------------------------------------------------------
# DATA LOADING — exactly as specified in the recipe
# ----------------------------------------------------------------------------
W1 = _R("4_Results/analysis_results", r"<local>/Pre-Thesis/code/window2_pol/analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>/Pre-Thesis/code/window2_pol/coin_universe.csv")

plr = pd.read_csv(W1 + "/processed_log_returns.csv")
Zdf = plr.pivot(index="date", columns="coin_id", values="z_log_return").sort_index()  # T x coins
X = Zdf.T.to_numpy(float)  # coins x T -> (n_coins, 364)
coins = list(Zdf.columns)
uni = pd.read_csv(UNI)
cat = uni.set_index("coin_id")["category"].to_dict()
y_true = [cat[c] for c in coins]  # 7 economic categories

lines = []


def emit(s=""):
    print(s)
    lines.append(s)


emit("=" * 100)
emit("EXPERIMENT 1 — DOES AVERAGE LINKAGE HANDICAP DTW?")
emit("=" * 100)
emit()
emit(f"X shape (coins x T)      : {X.shape}")
emit(f"n coins                  : {len(coins)}")
emit(f"NaNs in X                : {int(np.isnan(X).sum())}")
emit(f"categories (unique)      : {sorted(set(y_true))}")
emit(f"n categories             : {len(set(y_true))}")
cnt = pd.Series(y_true).value_counts().sort_index()
emit("category sizes           : " + ", ".join(f"{k}={v}" for k, v in cnt.items()))
emit()

if np.isnan(X).any():
    emit("!! WARNING: X contains NaN. Aborting — indices would be invalid.")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    sys.exit(1)

# ----------------------------------------------------------------------------
# DISTANCE MATRICES — all on the SAME X
# ----------------------------------------------------------------------------
T = X.shape[1]
radius = max(1, int(0.10 * T))
emit(f"Sakoe-Chiba radius       : {radius}  (10% of T={T})")
emit("Computing DTW distance matrix ...")
D_dtw = cdist_dtw(X, global_constraint="sakoe_chiba", sakoe_chiba_radius=radius)
D_euc = squareform(pdist(X, "euclidean"))
D_pear = 1 - np.corrcoef(X)
emit("Distance matrices done.")
emit()

METRICS = {"DTW": D_dtw, "Euclidean": D_euc, "Pearson": D_pear}
LINKAGES = ["average", "complete", "ward", "single"]
KS = [2, 3, 4, 5, 6]


def cluster(D, k, method):
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=k, criterion="maxclust")


def sizes_str(lab):
    _, c = np.unique(lab, return_counts=True)
    return "/".join(str(int(x)) for x in sorted(c, reverse=True))


def is_degenerate(lab):
    _, c = np.unique(lab, return_counts=True)
    return bool((c == 1).any())


# ----------------------------------------------------------------------------
# GRID
# ----------------------------------------------------------------------------
rows = []
labels_store = {}  # (metric, linkage, k) -> labels

for mname, D in METRICS.items():
    for meth in LINKAGES:
        for k in KS:
            rec = {
                "metric": mname,
                "linkage": meth,
                "k": k,
                "sizes": "",
                "k_eff": np.nan,
                "sil_own": np.nan,
                "sil_common": np.nan,
                "dbi_common": np.nan,
                "ari_cat": np.nan,
                "degenerate": "",
                "error": "",
            }
            try:
                lab = cluster(D.copy(), k, meth)
                labels_store[(mname, meth, k)] = lab
                k_eff = len(np.unique(lab))
                rec["sizes"] = sizes_str(lab)
                rec["k_eff"] = k_eff
                rec["degenerate"] = "YES" if is_degenerate(lab) else "no"
                if k_eff < 2:
                    rec["error"] = "only 1 effective cluster"
                else:
                    Ds = (D + D.T) / 2
                    np.fill_diagonal(Ds, 0)
                    rec["sil_own"] = silhouette_score(Ds, lab, metric="precomputed")
                    rec["sil_common"] = silhouette_score(X, lab, metric="euclidean")
                    rec["dbi_common"] = davies_bouldin_score(X, lab)
                    rec["ari_cat"] = adjusted_rand_score(y_true, lab)
            except Exception as e:  # report plainly, never fake a number
                rec["error"] = f"{type(e).__name__}: {e}"
            rows.append(rec)

df = pd.DataFrame(rows)


def fmt(v):
    return "  n/a  " if (isinstance(v, float) and np.isnan(v)) else f"{v:.4f}"


# ----------------------------------------------------------------------------
# FULL GRID TABLE
# ----------------------------------------------------------------------------
emit("=" * 100)
emit("FULL GRID — 3 metrics x 4 linkages x K=2..6  (60 cells)")
emit("  sil_own    = silhouette on the metric's OWN distance matrix (NOT comparable across metrics)")
emit("  sil_common = silhouette of the SAME partition on shared feature space X (COMPARABLE, higher better)")
emit("  dbi_common = Davies-Bouldin on shared X (COMPARABLE, LOWER better)")
emit("  ari_cat    = ARI vs 7 economic categories (COMPARABLE + external, higher better)")
emit("=" * 100)
emit()
hdr = f"{'metric':<10} {'linkage':<9} {'K':>2} {'sizes':<22} {'sil_own':>9} {'sil_com':>9} {'dbi_com':>9} {'ari_cat':>9}  {'degen':<5} {'note'}"
emit(hdr)
emit("-" * len(hdr))
for mname in METRICS:
    for meth in LINKAGES:
        sub = df[(df.metric == mname) & (df.linkage == meth)]
        for _, r in sub.iterrows():
            note = r["error"] if r["error"] else ""
            emit(
                f"{r['metric']:<10} {r['linkage']:<9} {r['k']:>2} {r['sizes']:<22} "
                f"{fmt(r['sil_own']):>9} {fmt(r['sil_common']):>9} {fmt(r['dbi_common']):>9} "
                f"{fmt(r['ari_cat']):>9}  {r['degenerate']:<5} {note}"
            )
        emit()

# ----------------------------------------------------------------------------
# (a) CHAINING
# ----------------------------------------------------------------------------
emit("=" * 100)
emit("(a) DOES DTW's CHAINING DISAPPEAR WITH COMPLETE / WARD?")
emit("=" * 100)
emit()
emit("Chaining signature = largest cluster absorbs nearly everything; the rest are singletons.")
emit(f"Reported: largest-cluster share of {X.shape[0]} coins, and how many singleton clusters exist.")
emit()
hdr2 = f"{'metric':<10} {'linkage':<9} {'K':>2} {'sizes':<24} {'max_share':>9} {'n_singleton':>11} {'chaining?':>10}"
emit(hdr2)
emit("-" * len(hdr2))
n = len(coins)
chain_summary = {}
for mname in METRICS:
    for meth in LINKAGES:
        for k in KS:
            lab = labels_store.get((mname, meth, k))
            if lab is None:
                continue
            _, c = np.unique(lab, return_counts=True)
            share = c.max() / n
            nsing = int((c == 1).sum())
            # operational definition: biggest cluster >= 90% of coins AND >=1 singleton
            chaining = (share >= 0.90) and (nsing >= 1)
            chain_summary[(mname, meth, k)] = chaining
            emit(
                f"{mname:<10} {meth:<9} {k:>2} {sizes_str(lab):<24} {share:>9.4f} {nsing:>11} "
                f"{('YES' if chaining else 'no'):>10}"
            )
        emit()

emit("Chaining-cell count per metric x linkage (out of 5 K-values):")
emit(f"{'metric':<10} " + " ".join(f"{m:>10}" for m in LINKAGES))
for mname in METRICS:
    counts = [sum(chain_summary.get((mname, meth, k), False) for k in KS) for meth in LINKAGES]
    emit(f"{mname:<10} " + " ".join(f"{c:>10}" for c in counts))
emit()

# --- who gets isolated? the degenerate 48/1 partition, per metric --------------
emit("WHICH COIN IS ISOLATED IN THE DEGENERATE 48/1 PARTITION (average & single, K=2)?")
emit("-" * 100)
for meth in ["average", "single"]:
    for mname in METRICS:
        lab = labels_store.get((mname, meth, 2))
        if lab is None:
            continue
        u, c = np.unique(lab, return_counts=True)
        sing = u[c == 1]
        who = [coins[i] for i in range(len(coins)) if lab[i] in sing]
        emit(f"  {meth:<9} {mname:<10} sizes={sizes_str(lab):<10} isolated={who}")
emit()
emit("  NOTE: the 48/1 SHAPE is produced by ALL THREE metrics, not just DTW. The identity of the")
emit("  isolated coin differs (DTW picks frax, the baselines pick usd-coin) but both are")
emit("  stablecoins. The degeneracy is therefore a property of the DATA + linkage, not of DTW.")
emit()

# ----------------------------------------------------------------------------
# (b) BEST LINKAGE PER METRIC, then head-to-head
# ----------------------------------------------------------------------------
emit("=" * 100)
emit("(b) AT EACH METRIC'S *BEST* LINKAGE, DOES DTW BEAT THE BASELINES?")
emit("=" * 100)
emit()
emit("Selection rule (fixed in advance, applied identically to all 3 metrics):")
emit("  for each (metric, linkage), take the best sil_common over K=2..6; the linkage with the")
emit("  highest such value is that metric's best linkage. Then compare metrics at their own best.")
emit("  Non-degenerate cells only for the 'clean' variant, all cells for the 'raw' variant.")
emit()

for variant, only_clean in [("RAW (degenerate partitions allowed)", False),
                            ("CLEAN (singleton clusters excluded)", True)]:
    emit("-" * 100)
    emit(f"VARIANT: {variant}")
    emit("-" * 100)
    d = df.dropna(subset=["sil_common"]).copy()
    if only_clean:
        d = d[d.degenerate == "no"]
    if d.empty:
        emit("  no cells survive this filter.")
        emit()
        continue

    best = {}
    for mname in METRICS:
        sub = d[d.metric == mname]
        if sub.empty:
            emit(f"  {mname}: no non-degenerate cell at any linkage/K.")
            continue
        # best linkage by max sil_common across K
        per_link = sub.groupby("linkage")["sil_common"].max()
        best_link = per_link.idxmax()
        srow = sub[sub.linkage == best_link].sort_values("sil_common", ascending=False).iloc[0]
        best[mname] = srow
        emit(
            f"  {mname:<10} best linkage = {best_link:<9} (best over K by sil_common)  "
            f"K={int(srow['k'])}  sizes={srow['sizes']}"
        )
    emit()
    if len(best) < 2:
        emit("  not enough metrics to compare.")
        emit()
        continue

    hdr3 = f"{'metric':<10} {'linkage':<9} {'K':>2} {'sizes':<22} {'sil_com':>9} {'dbi_com':>9} {'ari_cat':>9}"
    emit(hdr3)
    emit("-" * len(hdr3))
    for mname, r in best.items():
        emit(
            f"{mname:<10} {r['linkage']:<9} {int(r['k']):>2} {r['sizes']:<22} "
            f"{r['sil_common']:>9.4f} {r['dbi_common']:>9.4f} {r['ari_cat']:>9.4f}"
        )
    emit()
    if "DTW" in best:
        rd = best["DTW"]
        for crit, better, label in [
            ("sil_common", "higher", "sil_common"),
            ("dbi_common", "lower", "dbi_common"),
            ("ari_cat", "higher", "ari_cat"),
        ]:
            others = {m: best[m][crit] for m in best if m != "DTW"}
            if better == "higher":
                win = all(rd[crit] > v for v in others.values())
            else:
                win = all(rd[crit] < v for v in others.values())
            oth = ", ".join(f"{m}={v:.4f}" for m, v in others.items())
            emit(
                f"  {label:<11} DTW={rd[crit]:.4f}  vs  {oth}   -> DTW "
                f"{'WINS' if win else 'LOSES'}"
            )
    emit()

# Also: fair per-(linkage,K) head-to-head — DTW vs each baseline in matched cells
emit("=" * 100)
emit("(b-extra) MATCHED-CELL HEAD-TO-HEAD: DTW vs baselines at the SAME (linkage, K)")
emit("=" * 100)
emit()
emit("For every (linkage, K) where all 3 metrics produced a valid partition, count how often")
emit("DTW is strictly better than BOTH baselines on each comparable index.")
emit()
tot = 0
wins = {"sil_common": 0, "dbi_common": 0, "ari_cat": 0}
detail = []
for meth in LINKAGES:
    for k in KS:
        got = {}
        for mname in METRICS:
            r = df[(df.metric == mname) & (df.linkage == meth) & (df.k == k)]
            if r.empty or pd.isna(r.iloc[0]["sil_common"]):
                got = {}
                break
            got[mname] = r.iloc[0]
        if len(got) != 3:
            continue
        tot += 1
        d_s = got["DTW"]["sil_common"] > max(got["Euclidean"]["sil_common"], got["Pearson"]["sil_common"])
        d_d = got["DTW"]["dbi_common"] < min(got["Euclidean"]["dbi_common"], got["Pearson"]["dbi_common"])
        d_a = got["DTW"]["ari_cat"] > max(got["Euclidean"]["ari_cat"], got["Pearson"]["ari_cat"])
        wins["sil_common"] += int(d_s)
        wins["dbi_common"] += int(d_d)
        wins["ari_cat"] += int(d_a)
        detail.append((meth, k, d_s, d_d, d_a))

hdr4 = f"{'linkage':<9} {'K':>2} {'DTW>both sil':>13} {'DTW<both dbi':>13} {'DTW>both ari':>13}"
emit(hdr4)
emit("-" * len(hdr4))
for meth, k, a, b, c in detail:
    emit(f"{meth:<9} {k:>2} {('YES' if a else 'no'):>13} {('YES' if b else 'no'):>13} {('YES' if c else 'no'):>13}")
emit()
emit(f"DTW strictly beats BOTH baselines in matched cells (out of {tot} comparable cells):")
for kk, vv in wins.items():
    emit(f"  {kk:<11} {vv}/{tot}  ({100.0 * vv / tot:.1f}%)" if tot else f"  {kk}: n/a")
emit()

# ----------------------------------------------------------------------------
# (c) EUCLIDEAN vs PEARSON — identical partitions?
# ----------------------------------------------------------------------------
emit("=" * 100)
emit("(c) DO EUCLIDEAN AND PEARSON GIVE IDENTICAL PARTITIONS AT EVERY LINKAGE?")
emit("=" * 100)
emit()
# structural check on the distance matrices themselves
iu = np.triu_indices(len(coins), 1)
d_e = D_euc[iu]
d_p = D_pear[iu]
r_pearson_corr = np.corrcoef(d_e, d_p)[0, 1]
from scipy.stats import spearmanr

rho, _ = spearmanr(d_e, d_p)
emit("Structural relation between the two distance matrices (off-diagonal, n=%d pairs):" % len(d_e))
emit(f"  Pearson r(D_euc, D_pear)  = {r_pearson_corr:.4f}")
emit(f"  Spearman rho              = {rho:.4f}")
# check the theoretical identity: on z-scored rows, euclid^2 = 2*T*(1-corr) => D_euc = sqrt(2*T)*sqrt(D_pear)
pred = np.sqrt(2.0 * T) * np.sqrt(np.clip(d_p, 0, None))
maxdev = np.max(np.abs(pred - d_e))
emit(f"  max|sqrt(2T*D_pear) - D_euc| = {maxdev:.6f}   (0 => D_euc is a monotone transform of D_pear)")
ssq = (X ** 2).sum(1)
emit(f"  row sum-of-squares of X: min={ssq.min():.4f} max={ssq.max():.4f} (== T={T} => rows exactly z-scored)")
emit(f"  max|D_euc^2 - 2T(1-corr)| = {np.max(np.abs(d_e ** 2 - 2.0 * T * d_p)):.3e}  (ALGEBRAIC IDENTITY)")
emit("  If this deviation is ~0, the two matrices are monotonically equivalent, so ANY linkage that")
emit("  depends only on the ORDER of distances (single, complete) must give identical partitions.")
emit("  average/ward use distance MAGNITUDES, so they may differ.")
emit()

hdr5 = f"{'linkage':<9} {'K':>2} {'ARI(Euc,Pear)':>14} {'identical?':>11} {'euc sizes':<20} {'pear sizes':<20}"
emit(hdr5)
emit("-" * len(hdr5))
all_one = True
for meth in LINKAGES:
    for k in KS:
        le = labels_store.get(("Euclidean", meth, k))
        lp = labels_store.get(("Pearson", meth, k))
        if le is None or lp is None:
            continue
        a = adjusted_rand_score(le, lp)
        ident = np.array_equal(
            pd.factorize(le)[0], pd.factorize(lp)[0]
        ) or abs(a - 1.0) < 1e-12
        if abs(a - 1.0) > 1e-12:
            all_one = False
        emit(
            f"{meth:<9} {k:>2} {a:>14.4f} {('YES' if ident else 'NO'):>11} "
            f"{sizes_str(le):<20} {sizes_str(lp):<20}"
        )
    emit()
emit(f"ARI(Euclidean, Pearson) == 1.0000 in EVERY linkage x K cell? -> {'YES' if all_one else 'NO'}")
emit()

# ----------------------------------------------------------------------------
# CAVEATS
# ----------------------------------------------------------------------------
emit("=" * 100)
emit("CAVEATS (must be carried into the thesis)")
emit("=" * 100)
emit()
emit("1. WARD ON PRECOMPUTED NON-EUCLIDEAN DISTANCE — THEORETICALLY IMPROPER.")
emit("   scipy's ward/centroid/median assume the condensed vector holds EUCLIDEAN distances")
emit("   between points in a real inner-product space. D_dtw is not a Euclidean embedding")
emit("   (DTW violates the triangle inequality), and D_pear = 1-corr is not Euclidean either")
emit("   (sqrt(1-corr) is). scipy computes these WITHOUT complaint and the numbers LOOK fine,")
emit("   but the Lance-Williams update is then not minimising any real variance criterion.")
emit("   -> DTW+ward and Pearson+ward rows are reported for completeness and MUST be flagged")
emit("      as heuristic, not as a valid Ward clustering. Euclidean+ward is the only proper one.")
emit()
emit("2. sil_own IS NOT COMPARABLE ACROSS METRICS. Each metric's silhouette is computed on its")
emit("   own distance scale. A higher DTW sil_own than Euclidean sil_own proves nothing. This is")
emit("   exactly the comparison the original paper made. Only sil_common / dbi_common / ari_cat")
emit("   are legitimate cross-metric comparisons because they judge the PARTITION on shared X.")
emit()
emit("3. sil_common and dbi_common are Euclidean-geometry criteria on X. They therefore mildly")
emit("   FAVOUR the Euclidean baseline by construction (it optimises the same geometry).")
emit("   ari_cat is the neutral referee: it is external and metric-agnostic.")
emit()
emit("4. DTW alignment on z-scored daily log returns warps the TIME axis. Cross-sectional")
emit("   co-movement (what crypto 'correlation' means) is destroyed by that warping: two coins")
emit("   that crashed on DIFFERENT days can be matched. This is a modelling caveat, not a bug.")
emit()
emit(f"5. n={X.shape[0]} coins, 7 categories, single window. No bootstrap / no significance test here.")
emit("   Differences of a few thousandths in sil_common should not be read as real.")
emit()

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\n[written] {OUT}")
