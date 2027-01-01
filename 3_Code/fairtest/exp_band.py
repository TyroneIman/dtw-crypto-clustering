"""
EKSPERIMEN 4 — SENSITIVITAS SAKOE-CHIBA BAND
Fair test: does ANY Sakoe-Chiba band width make DTW beat linear baselines?
Plus: does DTW converge to Euclidean at very small bands (paper's claim)?

Reproducible: no tuning, no cherry-picking. All metrics reported for all bands.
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
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score)
from tslearn.metrics import cdist_dtw

OUT = _R("4_Results/fairtest_output/out_band.txt", r"<local>\Pre-Thesis\code\fairtest_w2\out_band.txt")
_lines = []


def P(s=""):
    print(s)
    _lines.append(str(s))


# ---------------------------------------------------------------- DATA LOADING
W1 = _R("4_Results/analysis_results", r"<local>/Pre-Thesis/code/window2_pol/analysis_results")
UNI = _R("2_Dataset/coin_universe.csv", r"<local>/Pre-Thesis/code/window2_pol/coin_universe.csv")
plr = pd.read_csv(W1 + "/processed_log_returns.csv")
Zdf = plr.pivot(index='date', columns='coin_id', values='z_log_return').sort_index()
X = Zdf.T.to_numpy(float)          # coins x T
coins = list(Zdf.columns)
uni = pd.read_csv(UNI)
cat = uni.set_index('coin_id')['category'].to_dict()
y_true = [cat[c] for c in coins]

T = X.shape[1]
P("=" * 100)
P("EKSPERIMEN 4 — SENSITIVITAS SAKOE-CHIBA BAND")
P("=" * 100)
P(f"X shape (coins x T) : {X.shape}")
P(f"NaN in X            : {int(np.isnan(X).sum())}")
P(f"n coins             : {len(coins)}")
P(f"n categories        : {len(set(y_true))}  -> {sorted(set(y_true))}")
P(f"category sizes      : {dict(pd.Series(y_true).value_counts().sort_index())}")
P()

# ------------------------------------------------------------------ CLUSTERING
def cluster(D, k, method):
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, t=k, criterion='maxclust')


def evaluate(D, lab):
    """4 indices. sil_own on D; sil_common/dbi_common on shared X; ari vs categories."""
    nuniq = len(np.unique(lab))
    if nuniq < 2:
        return dict(sil_own=np.nan, sil_common=np.nan, dbi_common=np.nan,
                    ari_cat=adjusted_rand_score(y_true, lab))
    Ds = (D + D.T) / 2.0
    np.fill_diagonal(Ds, 0)
    return dict(
        sil_own=silhouette_score(Ds, lab, metric='precomputed'),
        sil_common=silhouette_score(X, lab, metric='euclidean'),
        dbi_common=davies_bouldin_score(X, lab),
        ari_cat=adjusted_rand_score(y_true, lab),
    )


def sizes_str(lab):
    _, c = np.unique(lab, return_counts=True)
    return "/".join(str(int(x)) for x in sorted(c, reverse=True))


def degenerate(lab):
    _, c = np.unique(lab, return_counts=True)
    return int((c == 1).sum())


# ------------------------------------------------------- DISTANCE MATRICES
P("-" * 100)
P("BUILDING DISTANCE MATRICES (all on the SAME X)")
P("-" * 100)

BANDS = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
Dmats = {}   # name -> (D, radius_or_None)

for b in BANDS:
    r = max(1, int(b * T))
    P(f"  DTW sakoe_chiba band={b:.0%}  radius={r:3d} days ... ", )
    Dmats[f"dtw_{int(b*100)}pct"] = (
        cdist_dtw(X, global_constraint='sakoe_chiba', sakoe_chiba_radius=r), r)

P("  DTW full (no constraint) ...")
Dmats["dtw_full"] = (cdist_dtw(X), None)

D_euc = squareform(pdist(X, 'euclidean'))
D_pear = 1 - np.corrcoef(X)
Dmats["euclidean"] = (D_euc, None)
Dmats["pearson"] = (D_pear, None)

# NOTE: X is z-scored per coin, so D_euc = sqrt(2T*(1-r)) EXACTLY -> Euclidean is a
# monotone transform of Pearson distance. They are not independent baselines here.
_iu0 = np.triu_indices(X.shape[0], k=1)
_dev = np.abs(D_euc[_iu0] - np.sqrt(2 * T * D_pear[_iu0])).max()
P()
P(f"SANITY: rows of X are z-scored (max|mean|={np.abs(X.mean(1)).max():.2e}, "
  f"sd in [{X.std(1).min():.6f},{X.std(1).max():.6f}])")
P(f"        => D_euc == sqrt(2T*(1-corr)) exactly; max deviation = {_dev:.3e}")
P("        => euclidean and pearson are the SAME ordering, not two independent baselines.")

P()
P(f"radius per band (T={T}): " +
  ", ".join(f"{b:.0%}->{max(1,int(b*T))}d" for b in BANDS) + ", full->unconstrained")
P()

# --------------------------------------------------------- MAIN RESULTS TABLE
METHODS = ['average', 'complete']
KS = [2, 3, 4, 5, 6]
rows = []
degen_notes = []

for name, (D, r) in Dmats.items():
    for m in METHODS:
        for k in KS:
            lab = cluster(D.copy(), k, m)
            res = evaluate(D.copy(), lab)
            nsing = degenerate(lab)
            rows.append(dict(metric=name, radius=(r if r is not None else -1),
                             linkage=m, k=k, k_eff=len(np.unique(lab)),
                             sizes=sizes_str(lab), singletons=nsing, **res))
            if nsing > 0:
                degen_notes.append(f"{name:12s} {m:8s} K={k}  sizes={sizes_str(lab)}  "
                                   f"({nsing} singleton cluster(s))")

R = pd.DataFrame(rows)

P("=" * 100)
P("FULL RESULTS — sil_own (metric's OWN D, NOT comparable across metrics)")
P("               sil_common / dbi_common / ari_cat (shared X, COMPARABLE)")
P("=" * 100)
for m in METHODS:
    P()
    P(f"### LINKAGE = {m.upper()}")
    P(f"{'metric':<12} {'rad':>4} {'K':>2} {'sizes':<18} {'sil_own':>9} "
      f"{'sil_common':>11} {'dbi_common':>11} {'ari_cat':>9}")
    P("-" * 100)
    sub = R[R.linkage == m]
    for name in Dmats:
        s2 = sub[sub.metric == name]
        for _, x in s2.iterrows():
            rad = "-" if x.radius < 0 else str(int(x.radius))
            P(f"{x.metric:<12} {rad:>4} {x.k:>2} {x.sizes:<18} {x.sil_own:>9.4f} "
              f"{x.sil_common:>11.4f} {x.dbi_common:>11.4f} {x.ari_cat:>9.4f}")
        P("-" * 100)

# ------------------------------------------------- DEGENERATE PARTITION REPORT
P()
P("=" * 100)
P("DEGENERATE PARTITIONS (>=1 cluster of size 1)")
P("=" * 100)
if degen_notes:
    for d in degen_notes:
        P("  " + d)
    P(f"  TOTAL: {len(degen_notes)} of {len(R)} configurations are degenerate.")
else:
    P("  none")

# ------------------------------------- (a) DOES ANY BAND MAKE DTW WIN?
P()
P("=" * 100)
P("(a) DOES ANY BAND MAKE DTW BEAT THE BASELINES?")
P("=" * 100)

dtw_names = [n for n in Dmats if n.startswith("dtw")]
base_names = ["euclidean", "pearson"]

P()
P("BEST-CASE per metric (max over linkage x K), on COMPARABLE indices:")
P(f"{'metric':<12} {'best sil_common':>16} {'@cfg':<18} {'best ari_cat':>13} {'@cfg':<18} "
  f"{'best dbi_common':>16} {'@cfg':<18}")
P("-" * 118)
best = {}
for name in list(dtw_names) + base_names:
    s = R[R.metric == name].dropna(subset=['sil_common'])
    i1 = s.sil_common.idxmax()
    i2 = s.ari_cat.idxmax()
    i3 = s.dbi_common.idxmin()   # DBI: lower is better
    c1 = f"{s.loc[i1].linkage[:4]}/K={s.loc[i1].k}"
    c2 = f"{s.loc[i2].linkage[:4]}/K={s.loc[i2].k}"
    c3 = f"{s.loc[i3].linkage[:4]}/K={s.loc[i3].k}"
    best[name] = dict(sil=s.loc[i1].sil_common, ari=s.loc[i2].ari_cat,
                      dbi=s.loc[i3].dbi_common)
    P(f"{name:<12} {s.loc[i1].sil_common:>16.4f} {c1:<18} {s.loc[i2].ari_cat:>13.4f} "
      f"{c2:<18} {s.loc[i3].dbi_common:>16.4f} {c3:<18}")

euc_sil, euc_ari, euc_dbi = best['euclidean']['sil'], best['euclidean']['ari'], best['euclidean']['dbi']
pea_sil, pea_ari, pea_dbi = best['pearson']['sil'], best['pearson']['ari'], best['pearson']['dbi']
bl_sil, bl_ari, bl_dbi = max(euc_sil, pea_sil), max(euc_ari, pea_ari), min(euc_dbi, pea_dbi)

P()
P(f"Baseline best-of (euclidean, pearson): sil_common={bl_sil:.4f}  "
  f"ari_cat={bl_ari:.4f}  dbi_common={bl_dbi:.4f} (lower better)")
P()
P("VERDICT per DTW band (best-case DTW vs best-case baseline):")
P(f"{'band':<12} {'sil_common':>11} {'vs bl':>9} {'win?':>6} {'ari_cat':>9} {'vs bl':>9} "
  f"{'win?':>6} {'dbi_common':>11} {'vs bl':>9} {'win?':>6}")
P("-" * 106)
for name in dtw_names:
    d = best[name]
    w1 = "YES" if d['sil'] > bl_sil else "no"
    w2 = "YES" if d['ari'] > bl_ari else "no"
    w3 = "YES" if d['dbi'] < bl_dbi else "no"
    P(f"{name:<12} {d['sil']:>11.4f} {d['sil']-bl_sil:>+9.4f} {w1:>6} "
      f"{d['ari']:>9.4f} {d['ari']-bl_ari:>+9.4f} {w2:>6} "
      f"{d['dbi']:>11.4f} {d['dbi']-bl_dbi:>+9.4f} {w3:>6}")

# head-to-head matched configuration (same linkage, same K)
P()
P("HEAD-TO-HEAD, matched config (same linkage & K) — count of DTW wins over EUCLIDEAN:")
P(f"{'band':<12} {'sil_common W-L':>16} {'ari_cat W-L':>14} {'dbi_common W-L':>16} {'/10 configs'}")
P("-" * 80)
for name in dtw_names:
    ws = wa = wd = 0
    for m in METHODS:
        for k in KS:
            a = R[(R.metric == name) & (R.linkage == m) & (R.k == k)].iloc[0]
            b = R[(R.metric == 'euclidean') & (R.linkage == m) & (R.k == k)].iloc[0]
            if a.sil_common > b.sil_common:
                ws += 1
            if a.ari_cat > b.ari_cat:
                wa += 1
            if a.dbi_common < b.dbi_common:
                wd += 1
    n = len(METHODS) * len(KS)
    P(f"{name:<12} {f'{ws}-{n-ws}':>16} {f'{wa}-{n-wa}':>14} {f'{wd}-{n-wd}':>16}")

# --------- (a2) SAME VERDICT, BUT RESTRICTED TO NON-DEGENERATE PARTITIONS
P()
P("=" * 100)
P("(a2) ROBUSTNESS: same verdict using ONLY NON-DEGENERATE partitions (no singleton cluster)")
P("=" * 100)
P("Rationale: most best-case rows above are degenerate (e.g. 48/1, 47/1/1). A singleton")
P("cluster inflates silhouette/DBI without describing any real structure, so the")
P("'best-case' comparison can be decided by an artifact. Here we drop every config with a")
P("cluster of size 1 and recompute the best case.")
P()
ND = R[R.singletons == 0].dropna(subset=['sil_common'])
P(f"Non-degenerate configs surviving: {len(ND)} of {len(R)}")
if len(ND) == 0:
    P("  NONE survive -> comparison impossible on non-degenerate partitions.")
else:
    P()
    P(f"{'metric':<12} {'n_cfg':>5} {'best sil_common':>16} {'@cfg':<14} "
      f"{'best ari_cat':>13} {'@cfg':<14} {'best dbi_common':>16} {'@cfg':<14}")
    P("-" * 106)
    bestND = {}
    for name in list(dtw_names) + base_names:
        s = ND[ND.metric == name]
        if len(s) == 0:
            P(f"{name:<12} {0:>5}   (no non-degenerate configuration)")
            continue
        i1, i2, i3 = s.sil_common.idxmax(), s.ari_cat.idxmax(), s.dbi_common.idxmin()
        bestND[name] = dict(sil=s.loc[i1].sil_common, ari=s.loc[i2].ari_cat,
                            dbi=s.loc[i3].dbi_common)
        P(f"{name:<12} {len(s):>5} {s.loc[i1].sil_common:>16.4f} "
          f"{s.loc[i1].linkage[:4]+'/K='+str(s.loc[i1].k):<14} "
          f"{s.loc[i2].ari_cat:>13.4f} {s.loc[i2].linkage[:4]+'/K='+str(s.loc[i2].k):<14} "
          f"{s.loc[i3].dbi_common:>16.4f} {s.loc[i3].linkage[:4]+'/K='+str(s.loc[i3].k):<14}")
    if all(n in bestND for n in base_names):
        b2_sil = max(bestND[n]['sil'] for n in base_names)
        b2_ari = max(bestND[n]['ari'] for n in base_names)
        b2_dbi = min(bestND[n]['dbi'] for n in base_names)
        P()
        P(f"Baseline best-of (non-degenerate): sil_common={b2_sil:.4f}  "
          f"ari_cat={b2_ari:.4f}  dbi_common={b2_dbi:.4f}")
        P()
        P(f"{'band':<12} {'sil_common':>11} {'win?':>6} {'ari_cat':>9} {'win?':>6} "
          f"{'dbi_common':>11} {'win?':>6}")
        P("-" * 70)
        for name in dtw_names:
            if name not in bestND:
                P(f"{name:<12}   (no non-degenerate configuration)")
                continue
            d = bestND[name]
            P(f"{name:<12} {d['sil']:>11.4f} {'YES' if d['sil']>b2_sil else 'no':>6} "
              f"{d['ari']:>9.4f} {'YES' if d['ari']>b2_ari else 'no':>6} "
              f"{d['dbi']:>11.4f} {'YES' if d['dbi']<b2_dbi else 'no':>6}")

# ---------------------------- (b) CONVERGENCE OF DTW -> EUCLIDEAN AT SMALL BAND
P()
P("=" * 100)
P("(b) DOES DTW CONVERGE TO EUCLIDEAN AS THE BAND SHRINKS?")
P("=" * 100)
P("Test: correlation of the off-diagonal distance vectors D_dtw(band) vs D_euc.")
P("At radius=0 DTW is EXACTLY Euclidean-on-squared-diffs (sqrt of SSD) -> corr must be 1.")
P()

iu = np.triu_indices(X.shape[0], k=1)
v_euc = D_euc[iu]

# add radius 0 and 1 explicitly to show the limit
extra = {}
for r in [0, 1, 2, 4]:
    extra[f"radius_{r}"] = cdist_dtw(X, global_constraint='sakoe_chiba',
                                     sakoe_chiba_radius=r)

P(f"{'config':<22} {'radius':>7} {'pearson r':>11} {'spearman r':>12} "
  f"{'max|dtw-euc|':>13} {'mean dtw/euc':>13}")
P("-" * 90)
conv_rows = []
for nm, D in extra.items():
    r = int(nm.split("_")[1])
    v = D[iu]
    pr = pearsonr(v, v_euc)[0]
    sr = spearmanr(v, v_euc)[0]
    conv_rows.append((r, pr))
    P(f"{'dtw sakoe r='+str(r):<22} {r:>7} {pr:>11.6f} {sr:>12.6f} "
      f"{np.max(np.abs(v-v_euc)):>13.6f} {np.mean(v/v_euc):>13.6f}")
for b in BANDS:
    r = max(1, int(b * T))
    v = Dmats[f"dtw_{int(b*100)}pct"][0][iu]
    pr = pearsonr(v, v_euc)[0]
    sr = spearmanr(v, v_euc)[0]
    conv_rows.append((r, pr))
    P(f"{'dtw band '+f'{b:.0%}':<22} {r:>7} {pr:>11.6f} {sr:>12.6f} "
      f"{np.max(np.abs(v-v_euc)):>13.6f} {np.mean(v/v_euc):>13.6f}")
v = Dmats['dtw_full'][0][iu]
P(f"{'dtw full':<22} {'-':>7} {pearsonr(v, v_euc)[0]:>11.6f} "
  f"{spearmanr(v, v_euc)[0]:>12.6f} {np.max(np.abs(v-v_euc)):>13.6f} "
  f"{np.mean(v/v_euc):>13.6f}")

P()
P("Monotonicity check (pearson r vs radius, ascending radius):")
conv_rows.sort()
prev = None
mono = True
for r, pr in conv_rows:
    flag = ""
    if prev is not None and pr > prev + 1e-12:
        flag = "  <-- r INCREASED vs smaller radius (non-monotone)"
        mono = False
    P(f"   radius={r:>3}  pearson_r={pr:.6f}{flag}")
    prev = pr
P(f"   monotone decreasing as radius grows: {mono}")

# ARI between DTW(small band) partitions and Euclidean partitions
P()
P("Partition-level convergence: ARI( DTW(band) partition , Euclidean partition ) same linkage/K")
P(f"{'band':<12} " + " ".join(f"{m[:4]}/K={k}" for m in METHODS for k in KS))
P("-" * 90)
for nm in ['radius_0', 'radius_1', 'radius_2', 'radius_4']:
    D = extra[nm]
    vals = []
    for m in METHODS:
        for k in KS:
            la = cluster(D.copy(), k, m)
            lb = cluster(D_euc.copy(), k, m)
            vals.append(adjusted_rand_score(la, lb))
    P(f"{nm:<12} " + " ".join(f"{x:8.4f}" for x in vals))
for b in BANDS:
    D = Dmats[f"dtw_{int(b*100)}pct"][0]
    vals = []
    for m in METHODS:
        for k in KS:
            la = cluster(D.copy(), k, m)
            lb = cluster(D_euc.copy(), k, m)
            vals.append(adjusted_rand_score(la, lb))
    P(f"{f'band {b:.0%}':<12} " + " ".join(f"{x:8.4f}" for x in vals))
D = Dmats['dtw_full'][0]
vals = []
for m in METHODS:
    for k in KS:
        la = cluster(D.copy(), k, m)
        lb = cluster(D_euc.copy(), k, m)
        vals.append(adjusted_rand_score(la, lb))
P(f"{'full':<12} " + " ".join(f"{x:8.4f}" for x in vals))

# ------------------------------------------------- IMPROPER LINKAGE (flagged)
P()
P("=" * 100)
P("CAVEAT RUN — ward/centroid/median on precomputed NON-EUCLIDEAN D")
P("THEORETICALLY IMPROPER (these linkages assume Euclidean coordinates; scipy will")
P("compute them anyway on a condensed non-Euclidean matrix -> results NOT trustworthy).")
P("Reported only for completeness; NOT used for any verdict above.")
P("=" * 100)
P(f"{'metric':<12} {'linkage':<9} {'K':>2} {'sizes':<18} {'sil_common':>11} {'ari_cat':>9}")
P("-" * 70)
for name in ['dtw_10pct', 'dtw_full', 'euclidean']:
    D = Dmats[name][0]
    for m in ['ward', 'centroid', 'median']:
        for k in [3, 5]:
            try:
                lab = cluster(D.copy(), k, m)
                r2 = evaluate(D.copy(), lab)
                P(f"{name:<12} {m:<9} {k:>2} {sizes_str(lab):<18} "
                  f"{r2['sil_common']:>11.4f} {r2['ari_cat']:>9.4f}   "
                  f"{'[IMPROPER]' if name != 'euclidean' else '[improper-on-precomputed]'}")
            except Exception as e:
                P(f"{name:<12} {m:<9} {k:>2}  ERROR: {e}")

# ---------------------------------------------------------------- SUMMARY
P()
P("=" * 100)
P("SUMMARY")
P("=" * 100)
any_win_sil = any(best[n]['sil'] > bl_sil for n in dtw_names)
any_win_ari = any(best[n]['ari'] > bl_ari for n in dtw_names)
any_win_dbi = any(best[n]['dbi'] < bl_dbi for n in dtw_names)
P(f"(a) Any band where best-case DTW > best-case baseline?")
P(f"      sil_common : {'YES' if any_win_sil else 'NO'}")
P(f"      ari_cat    : {'YES' if any_win_ari else 'NO'}")
P(f"      dbi_common : {'YES' if any_win_dbi else 'NO'}")
r0 = dict(conv_rows).get(0, float('nan'))
P(f"(b) pearson corr(D_dtw(radius=0), D_euc) = {r0:.6f}")
P(f"    corr at band 2%% (radius {max(1,int(0.02*T))}) = "
  f"{pearsonr(Dmats['dtw_2pct'][0][iu], v_euc)[0]:.6f}")
P(f"    corr at band 10%% (radius {max(1,int(0.10*T))}) = "
  f"{pearsonr(Dmats['dtw_10pct'][0][iu], v_euc)[0]:.6f}")
P(f"    corr full DTW = {pearsonr(Dmats['dtw_full'][0][iu], v_euc)[0]:.6f}")

with open(OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(_lines) + "\n")
print(f"\n[written] {OUT}")
