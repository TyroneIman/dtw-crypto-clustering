# -*- coding: utf-8 -*-
"""Angka & baris tabel revisi reviewer (30 Okt 2026), dibaca langsung dari 4_Results/revision_output.

Dipakai oleh build_icodit_springer_REVISI.py (naskah), make_cr_figures.py (Fig. 5) dan bahan presentasi, supaya setiap
angka di paper berasal dari output skrip yang sama (tidak diketik ulang).
"""
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
RO = os.path.join(FT, "4_Results", "revision_output")

r1 = pd.read_csv(os.path.join(RO, "r1_summary.csv"))
bands = pd.read_csv(os.path.join(RO, "r1_bands.csv"))
ident = pd.read_csv(os.path.join(RO, "r6_band_identity.csv")).set_index("band")
fs = {w: pd.read_csv(os.path.join(RO, "r2_forecast_summary_%s.csv" % w)).set_index("baseline") for w in ("main", "robustness")}
acc = {w: pd.read_csv(os.path.join(RO, "r2_forecast_%s.csv" % w)) for w in ("main", "robustness")}
comp = pd.read_csv(os.path.join(RO, "r3_composite_sensitivity.csv"))
reg = pd.read_csv(os.path.join(RO, "r4_regime_summary.csv"))
R5 = open(os.path.join(RO, "out_r5_mechanism_categories.txt"), encoding="utf-8").read()
R6 = open(os.path.join(RO, "out_r6_band_identity_ksens.txt"), encoding="utf-8").read()
VAL = pd.read_csv(os.path.join(FT, "2_Dataset", "regime", "binance_validation.csv"))   # 2 Nov: Binance (bukan Yahoo)

MAINW, ROBW = "MAIN (50 coins)", "ROBUSTNESS (49 coins)"
SH, SD, DB, AR = ("Silhouette, shared space", "Silhouette, DTW space", "Davies–Bouldin, shared space",
                  "External ARI vs categories")
IDX = [SH, SD, DB, AR]
LABEL = {SH: "Silhouette (shared)", SD: "Silhouette (DTW space)", DB: "Davies–Bouldin (shared)", AR: "ARI vs categories"}
REG_WIN = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26 main (paper, CoinGecko)"]
PAMT = [t for t in r1.test.unique() if str(t).startswith("PAM")][0]


def s(x, d=3):
    """Angka bertanda dengan minus tipografis (gaya paper)."""
    return ("%+.*f" % (d, x)).replace("-", "−")


def u(x, d=3):
    return ("%.*f" % (d, x)).replace("-", "−")


def ci(lo, hi, d=3):
    return "[%s, %s]" % (s(lo, d), s(hi, d))


def pv(p):
    return "<0.001" if p < 0.001 else "%.3f" % p


def p2(p):
    """p untuk teks berjalan: dua angka penting."""
    return "< 0.001" if p < 0.001 else ("= %.2f" % p if p >= 0.01 else "= %.3f" % p)


def mark(v):
    return {"DTW better": "▲", "Baseline better": "▼", "DTW-NN better": "▲"}.get(v, "")


def verdict(v):
    return {"DTW better": "DTW", "Baseline better": "Baseline", "No significant difference": "n.s.",
            "DTW-NN better": "DTW-NN"}[v]


def row(window, test, index):
    m = r1[(r1.window == window) & (r1.test == test) & (r1["index"] == index)]
    assert len(m) == 1, (window, test, index)
    return m.iloc[0]


def reg_get(win, part, item):
    m = reg[(reg.window == win) & (reg.part == part) & (reg["item"] == item)]
    assert len(m) == 1, (win, part, item)
    return m.iloc[0]


def grab(pattern, text, n=1):
    m = re.search(pattern, text, re.S)
    assert m, pattern
    return float(m.group(1)) if n == 1 else tuple(float(g) for g in m.groups())


# ----------------------------------------------------------------------------- tabel (baris berisi string)
def table4():
    """Pengganti Tabel 4: kelompok (judul baris, baris indeks)."""
    groups = []
    for title, w, t, idxs in (("Main window, 50 coins (20 cells)", MAINW, "main grid", IDX),
                              ("Stablecoins removed, 45 coins (20 cells)", MAINW, "stablecoins removed", IDX),
                              ("k-medoids, 50-restart PAM, K = 2…8 (7 cells)", MAINW, PAMT, [SH, SD, AR])):
        rows = []
        for ix in idxs:
            r = row(w, t, ix)
            rows.append([LABEL[ix], s(r.mean_adv), ci(r.ci_coin_lo, r.ci_coin_hi), "%d/%d/%d" % (r.wins, r.ties, r.losses),
                         pv(r.wilcoxon_p), verdict(r.verdict)])
        groups.append((title, rows))
    return groups


def table5():
    rows = []
    for b in ["2%", "5%", "10%", "15%", "20%", "30%", "none"]:
        bb = bands[bands.band == b].set_index("index"); ii = ident.loc[b]
        rows.append([b if b != "none" else "none", "%d" % ii.radius if b != "none" else "–", u(ii.spearman),
                     "%.2f" % ii.mean_ari] + ["%s%s" % (s(bb.loc[ix].mean_adv), mark(bb.loc[ix].verdict)) for ix in IDX])
    return rows


FC_NAMES = [("euc_nn", "Euclidean-NN (k = 5)"), ("ar1", "AR(1) with drift"), ("causal_majority", "Causal majority"),
            ("persistence", "Persistence (last 7 days)"), ("nir", "NIR (always DOWN)")]


def table6():
    rows = [["DTW-NN (k = 5)", "%.1f" % (100 * acc["main"].dtw_nn.mean()), "–", "–",
             "%.1f" % (100 * acc["robustness"].dtw_nn.mean()), "–", "–"]]
    for key, name in FC_NAMES:
        a, b = fs["main"].loc[key], fs["robustness"].loc[key]
        rows.append([name, "%.1f" % (100 * acc["main"][key].mean()), "%s%s" % (s(100 * a.mean_diff, 1), mark(a.verdict)),
                     pv(a.dm_p), "%.1f" % (100 * acc["robustness"][key].mean()),
                     "%s%s" % (s(100 * b.mean_diff, 1), mark(b.verdict)), pv(b.dm_p)])
    return rows


def table6_ci():
    """CI untuk teks (Tabel 6 hanya memuat selisih & p)."""
    return {(w, k): (fs[w].loc[k].ci_lo, fs[w].loc[k].ci_hi) for w in fs for k in fs[w].index}


def _pct0(x):
    return "0" if round(x) == 0 else s(x, 0)


def table8():
    rows = []
    for w in REG_WIN:
        f0, f1, f3 = (reg_get(w, "fair test", ix) for ix in (SH, SD, AR))
        n0, e0 = reg_get(w, "forecast", "DTW-NN vs nir"), reg_get(w, "forecast", "DTW-NN vs euc_nn")
        rows.append(["2025–26" if w.startswith("2025") else w.replace("-", "–"), "%d" % f0.n_coins,
                     "%s%%" % _pct0(100 * f0.btc_logret), "%.0f%%" % (100 * f0.frac_up), f0.regime,
                     "%s%s" % (s(f0.value), mark(f0.verdict)), "%s%s" % (s(f1.value), mark(f1.verdict)),
                     "%s%s" % (s(f3.value), mark(f3.verdict)),
                     "%s%s" % (s(100 * n0.value, 1), mark(n0.verdict)), "%s%s" % (s(100 * e0.value, 1), mark(e0.verdict))])
    pc = {ix: reg_get("pooled (5 windows)", "fair test pooled", ix) for ix in (SH, SD, AR)}
    pf = {b: reg_get("pooled (5 windows)", "forecast pooled", "DTW-NN vs " + b) for b in ("nir", "euc_nn")}

    def pmark(r):
        return "▲" if r.ci_lo > 0 else "▼" if r.ci_hi < 0 else ""
    rows.append(["Pooled", "", "", "", ""] + ["%s%s" % (s(pc[ix].value), pmark(pc[ix])) for ix in (SH, SD, AR)] +
                ["%s%s" % (s(100 * pf[b].value, 1), pmark(pf[b])) for b in ("nir", "euc_nn")])
    return rows


# ----------------------------------------------------------------------------- angka untuk teks
g = {ix: row(MAINW, "main grid", ix) for ix in IDX}
rb = {ix: row(ROBW, "main grid", ix) for ix in IDX}
ns = {ix: row(MAINW, "stablecoins removed", ix) for ix in IDX}
pam = {ix: row(MAINW, PAMT, ix) for ix in (SH, SD, AR)}
B = {b: bands[bands.band == b].set_index("index") for b in bands.band.unique()}
SIG_DTW_BANDS = [b for b in ["2%", "5%", "10%", "15%", "20%", "30%", "none"] if B[b].loc[SD].verdict == "DTW better"]
SIG_SH_BANDS = [b for b in ["2%", "5%", "10%", "15%", "20%", "30%", "none"] if B[b].loc[SH].verdict == "Baseline better"]
POOL = {ix: reg_get("pooled (5 windows)", "fair test pooled", ix) for ix in IDX}
POOLF = {b: reg_get("pooled (5 windows)", "forecast pooled", "DTW-NN vs " + b) for b in ("nir", "euc_nn", "ar1", "persistence")}
REG = {w: {ix: reg_get(w, "fair test", ix) for ix in IDX} for w in REG_WIN}
REGF = {w: {b: reg_get(w, "forecast", "DTW-NN vs " + b) for b in ("nir", "euc_nn", "ar1", "causal_majority", "persistence")}
        for w in REG_WIN}
main_blk = R5.split("ROBUSTNESS (49 coins) | T")[0]
LL_N, LL_PCT, LL_R0, LL_MAX = grab(r"MAIN \(50 coins\)\s+pasangan non-stablecoin\s+n=\s*(\d+) \| puncak \|korelasi silang\| "
                                   r"di lag 0:\s+([\d.]+)% \| median r\(lag 0\) ([\d.]+) \| median maks \|r\| lag 1-7 ([\d.]+)",
                                   main_blk, 4)
LL_REG = [float(x) for x in re.findall(r"\(Binance\)\s+pasangan non-stablecoin\s+n=\s*\d+ \| puncak \|korelasi silang\| di lag 0:"
                                       r"\s+([\d.]+)%", R5)]
WP_MEAN, WP_MAX, WP_P90, WP_OFF = grab(r"MAIN \(50 coins\)\s+pita 10% \(36 hari\) \| pasangan non-stablecoin n=\d+: median rata-rata "
                                       r"pergeseran ([\d.]+) hari, median pergeseran maks (\d+) hari \(P90 (\d+)\), median porsi "
                                       r"langkah di luar diagonal (\d+)%", main_blk, 4)
CAT_IN, CAT_OUT, CAT_DIFF, CAT_P = grab(r"MAIN \(50 coins\)\s+tanpa stablecoin r di dalam kategori ([\d.]+) vs antar kategori "
                                        r"([\d.]+) \| selisih \+([\d.]+) \| permutasi p ([\d.]+)", main_blk, 4)
CATS = {m[0].strip(): (float(m[1]), float(m[2])) for m in
        re.findall(r"\n\s{6}(\S[^\n]*?)\s+n=\s*\d+\s+r di dalam ([\d.]+) \| r dengan koin lain \(non-stablecoin\) ([\d.]+)", main_blk)}
WEAK_CATS = [k for k, (a, b) in CATS.items() if k != "Stablecoin" and a < b]
PC1, PC2 = grab(r"MAIN \(50 coins\)\s+PC1 menjelaskan ([\d.]+)% varians \(tanpa stablecoin; PC2 ([\d.]+)%\)", main_blk, 2)
VERS = re.search(r"\[D\] (Python [^\n]+)", R5).group(1).replace(" | ", ", ")
K_NIR, K_LO, K_HI = grab(r"main\s+NIR ([\d.]+)% \| rentang DTW-NN atas k = 3..9 \(50 titik uji penuh\): ([\d.]+)-([\d.]+)%", R6, 3)
cm = comp[comp.window == MAINW].set_index("scheme")
cr = comp[comp.window == ROBW].set_index("scheme")
DIR = cm.loc[[i for i in cm.index if i.startswith("Dirichlet")][0]]
DIR_R = cr.loc[[i for i in cr.index if i.startswith("Dirichlet")][0]]
NOSTAB_RHO = float(cm.loc["tanpa stabilitas (dinormalisasi)"].rho)
N_VALID = int(VAL.valid.sum())
I2, INONE = ident.loc["2%"], ident.loc["none"]
FM, FR = fs["main"], fs["robustness"]
NREG_DOWN = sum(REG[w][SH].regime == "bear" for w in REG_WIN)
NREG_UP = sum(REG[w][SH].regime == "bull" for w in REG_WIN)
assert NREG_DOWN + NREG_UP == 5, "ada jendela sideways: perbarui teks rezim"
# 31 Okt 2026: jendela rezim 50 koin (koin paper yang valid + pengganti, 3_Code/regime/1b_substitutes.py) dan uji sumber
# data (jendela utama, koin yang sama, harga Binance vs harga CoinGecko paper); sejak 2 Nov sumbernya Binance Vision
WU = pd.read_csv(os.path.join(FT, "2_Dataset", "regime", "window_universe.csv"))
N_SUB = {w: int((WU[WU.window == w].role != "paper").sum()) for w in REG_WIN[:4]}
N_FALLBACK = {w: int(WU[WU.window == w].role.str.contains("fallback").sum()) for w in REG_WIN[:4]}
SUBS = {w: list(WU[(WU.window == w) & (WU.role != "paper")].symbol) for w in REG_WIN[:4]}
N_STABLE = {w: int(((WU.window == w) & (WU.category == "Stablecoin")).sum()) for w in REG_WIN[:4]}   # Binance: USDT = kuotasi
SRC_WIN = ["2025-26 source check: Binance prices", "2025-26 source check: CoinGecko prices"]
SRC = {w: {ix: reg_get(w, "fair test", ix) for ix in IDX} for w in SRC_WIN}
SRCF = {w: {b: reg_get(w, "forecast", "DTW-NN vs " + b) for b in ("nir", "euc_nn", "ar1", "causal_majority", "persistence")}
        for w in SRC_WIN}
N_SRC = int(SRC[SRC_WIN[0]][SH].n_coins)
assert all(int(REG[w][SH].n_coins) == 50 for w in REG_WIN), "jendela rezim tidak 50 koin"
# teks: "Windows run 18 July to 17 July" -> rentang tanggal panel = rentang nominal (T boleh beda: tahun kabisat 2024,
# hari kosong di data sumber)
assert all(str(REG[w][SH].start)[:10] == "20%s-07-18" % w[2:4] and str(REG[w][SH].end)[:10] == "20%s-07-17" % w[5:7]
           for w in REG_WIN), "jendela rezim tidak penuh 18 Jul - 17 Jul"
assert int(SRC[SRC_WIN[1]][SH].n_coins) == N_SRC
assert all(SRC[SRC_WIN[0]][ix].verdict == SRC[SRC_WIN[1]][ix].verdict for ix in IDX), "camera-ready: uji sumber Binance vs CoinGecko harus 'same verdicts'"

# pengaman: pernyataan di naskah harus tetap benar bila skrip dijalankan ulang
assert g[SH].verdict == "Baseline better" and g[SD].verdict == g[DB].verdict == g[AR].verdict == "No significant difference"
assert rb[SH].verdict == "Baseline better" and all(rb[ix].verdict == "No significant difference" for ix in (SD, DB, AR))
assert all(ns[ix].verdict == "No significant difference" for ix in IDX)
assert all(pam[ix].verdict == "No significant difference" for ix in pam)
assert all(REG[w][SH].value < 0 for w in REG_WIN) and all(REG[w][SD].value > 0 for w in REG_WIN)
assert POOL[SH].ci_hi < 0 < POOL[SD].ci_lo and POOL[AR].ci_lo < 0 < POOL[AR].ci_hi
assert not any(REGF[w]["nir"].verdict == "DTW-NN better" for w in REG_WIN)
# 2 Nov (Binance): DTW-NN vs Euclidean-NN tidak lagi n.s. di semua jendela -> teks menyebut jendela yang signifikan
EUC_BETTER = [w for w in REG_WIN if REGF[w]["euc_nn"].verdict == "DTW-NN better"]
assert not any(REGF[w]["euc_nn"].verdict == "Baseline better" for w in REG_WIN)
assert POOLF["euc_nn"].ci_lo < 0 < POOLF["euc_nn"].ci_hi, "teks: DTW-NN dan Euclidean-NN setara bila digabung"
assert FM.loc["euc_nn"].verdict == FM.loc["ar1"].verdict == FM.loc["nir"].verdict == "No significant difference"
assert FM.loc["persistence"].verdict == FM.loc["causal_majority"].verdict == "DTW-NN better"
assert FR.loc["nir"].verdict == "No significant difference"
assert LL_PCT == 100.0 and set(SIG_SH_BANDS) == set(B) and not any(B[b].loc[DB].verdict == "DTW better" for b in B)

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for grp in table4():
        print(grp[0]); [print("   ", r) for r in grp[1]]
    [print(r) for r in table5()]
    [print(r) for r in table6()]
    [print(r) for r in table8()]
    print(SIG_DTW_BANDS, WEAK_CATS, PC1, VERS, K_LO, K_HI, DIR.rho, float(DIR.top3_same), NOSTAB_RHO, N_VALID)
