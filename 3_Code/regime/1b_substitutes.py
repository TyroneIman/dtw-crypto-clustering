# -*- coding: utf-8 -*-
"""Koin pengganti untuk empat jendela rezim (2021-22 ... 2024-25): setiap jendela tetap 50 koin dengan kuota kategori Tabel I.

2 Nov 2026: versi Binance Vision (versi Yahoo 31 Okt diarsipkan di _arsip_yahoo_2Nov/; alasan di binance_data.py).
Aturan (sama dengan versi Yahoo, kecuali sumber harga):
  1. Kuota per kategori = Tabel I (Large-Cap 10, DeFi 10, Infrastructure/L1-L2 8, Stablecoin 5, Meme 6, Exchange/GameFi 6,
     Privacy/Pay/Storage 5).
  2. Koin paper dipakai bila deret Binance-nya lolos validasi (1_fetch_binance.py) dan mencakup jendela (binance_data.covers:
     harga ada pada hari pertama dan terakhir jendela, cakupan >= 90%).
  3. Slot kosong diisi koin terbesar berikutnya dari kategori yang sama menurut urutan calon di cg_pool_snapshot.csv
     (kapitalisasi pasar CoinGecko 31 Okt 2026, maks. peringkat 500, token turunan dan koin paper tidak dicalonkan; cara
     menyusun kelompok dan urutan kekhususan kategori ada di _arsip_yahoo_2Nov/1b_substitutes.py yang membuat snapshot itu).
  4. Calon harus punya pasangan <SIMBOL>USDT di Binance yang mencakup jendela (aturan 2) dan lolos validasi yang SAMA dengan
     koin paper terhadap harga CoinGecko saat ini, dihitung pada 1 Apr - 30 Sep 2026 (API gratis CoinGecko kini menyajikan
     harga akhir Feb - Mar 2026 yang menyimpang dari unduhan 17 Jul 2026; sejak 1 Apr deret kembali sama).
  5. Cadangan: bila calon sebuah kategori habis, sisa slot diisi koin non-stablecoin terbesar yang lolos dari kategori mana
     pun, dengan label kategorinya sendiri (role = "substitute (fallback)").
`--reuse`: pilihan tidak diulang; hanya harga Binance koin pengganti di window_universe.csv yang diunduh ulang.
Output (2_Dataset/regime/): substitute_validation.csv, binance_daily_substitutes.csv, window_universe.csv
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binance_data import FT, OUT, covers, fetch, validate  # noqa: E402

UNI = pd.read_csv(os.path.join(FT, "2_Dataset", "coin_universe.csv"))
QUOTA = UNI.category.value_counts().to_dict()
CAT_ORDER = ["Large-Cap", "DeFi", "Infrastructure/L1-L2", "Stablecoin", "Meme", "Exchange/GameFi", "Privacy/Pay/Storage"]
WINDOWS = [("2021-22", "2021-07-18", "2022-07-17"), ("2022-23", "2022-07-18", "2023-07-17"),
           ("2023-24", "2023-07-18", "2024-07-17"), ("2024-25", "2024-07-18", "2025-07-17")]
VAL_START = pd.Timestamp("2026-04-01")   # aturan 4
UA = {"User-Agent": "Mozilla/5.0", "accept": "application/json"}


def log(s=""):
    print(s, flush=True)


if "--reuse" in sys.argv:
    U = pd.read_csv(os.path.join(OUT, "window_universe.csv"))
    sub = U[U.role != "paper"].drop_duplicates("coin_id")
    parts = []
    for r in sub.itertuples():
        d = fetch(r.pair)
        parts.append(d.assign(coin_id=r.coin_id, pair=r.pair))
    pd.concat(parts)[["date", "coin_id", "pair", "close", "volume"]].to_csv(
        os.path.join(OUT, "binance_daily_substitutes.csv"), index=False)
    log("--reuse: harga Binance %d koin pengganti diunduh ulang; window_universe.csv tidak diubah" % len(sub))
    sys.exit(0)


def cg_daily(cid):
    """Harga harian CoinGecko 365 hari terakhir (API gratis), tanggal = tanggal UTC stempel waktu."""
    url = "https://api.coingecko.com/api/v3/coins/%s/market_chart?vs_currency=usd&days=365" % cid
    last = None
    for k in range(6):
        try:
            j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read())
            time.sleep(4)                                       # batas laju API gratis CoinGecko
            by = {dt.datetime.utcfromtimestamp(t / 1000).strftime("%Y-%m-%d"): float(p) for t, p in j.get("prices", [])}
            return pd.DataFrame({"date": pd.to_datetime(list(by)), "price_usd": list(by.values())})
        except urllib.error.HTTPError as e:
            last = e
            time.sleep(65 if e.code == 429 else 3 + 3 * k)
        except Exception as e:
            last = e; time.sleep(3 + 3 * k)
    raise RuntimeError("%s: %s" % (cid, last))


# ------------------------------------------------------------------ urutan calon (snapshot 31 Okt)
S = pd.read_csv(os.path.join(OUT, "cg_pool_snapshot.csv"))
POOL = {c: list(g.sort_values("pool_rank").coin_id) for c, g in S.groupby("category")}
FUNC = S[S.category != "Large-Cap"].drop_duplicates("coin_id").set_index("coin_id").category.to_dict()
INFO = S.drop_duplicates("coin_id").set_index("coin_id")
FALLBACK = [c for c in INFO.sort_values("cg_market_cap_rank").index if FUNC.get(c, "Infrastructure/L1-L2") != "Stablecoin"]

# ------------------------------------------------------------------ koin paper per jendela
Y = pd.read_csv(os.path.join(OUT, "binance_daily.csv"), parse_dates=["date"])
VAL = pd.read_csv(os.path.join(OUT, "binance_validation.csv"))
VALID = set(VAL[VAL.valid].coin_id)
CAT = UNI.set_index("coin_id").category.to_dict()
SYM = UNI.set_index("coin_id").symbol.to_dict()
PAIR = VAL.set_index("coin_id").pair.to_dict()
paper_close = {c: g.set_index("date").close for c, g in Y.groupby("coin_id")}

binfo, rows, vinfo = {}, {}, {}


def binance_info(cid):
    if cid not in binfo:
        sym = str(INFO.loc[cid, "symbol"]).upper()
        pair = sym + "USDT"
        rec = dict(coin_id=cid, symbol=sym, name=INFO.loc[cid, "name"], category=FUNC.get(cid, "Infrastructure/L1-L2"),
                   pair=pair, first_date=None, last_date=None, overlap_days=0, median_price_ratio=None, logret_corr=None,
                   valid=None, note="")
        df = None
        if sym.isascii() and sym.isalnum():
            df = fetch(pair)
        if df is None:
            rec["note"] = "tidak ada pasangan USDT di Binance"
        else:
            rec.update(first_date=df.date.min().date(), last_date=df.date.max().date())
        binfo[cid] = df
        rows[cid] = rec
    return binfo[cid]


def valid(cid):
    if cid not in vinfo:
        rec = rows[cid]
        try:
            n, ratio, rc, ok = validate(binfo[cid], cg_daily(cid), rec["category"] == "Stablecoin", start=VAL_START)
            rec.update(overlap_days=n, median_price_ratio=round(ratio, 4), logret_corr=round(rc, 4), valid=ok,
                       note="" if ok else "gagal validasi")
        except Exception as e:
            ok = False; rec.update(valid=False, note="galat CoinGecko: %s" % str(e)[:70])
        vinfo[cid] = ok
        log("    validasi %-26s %-12s n=%3s rasio=%s r=%s %s" % (cid, rec["pair"], rec["overlap_days"],
            rec["median_price_ratio"], rec["logret_corr"], "LOLOS" if ok else rec["note"]))
    return vinfo[cid]


def try_add(cid, a, b, chosen):
    if cid in chosen or cid in CAT:
        return False
    close = binance_info(cid)
    if close is None or not covers(close.set_index("date").close, a, b)[0]:
        return False
    return valid(cid)


urows = []
for wname, a, b in WINDOWS:
    chosen = {c: (CAT[c], "paper") for c in UNI.coin_id if c in VALID and covers(paper_close[c], a, b)[0]}
    need = {cat: QUOTA[cat] - sum(1 for v in chosen.values() if v[0] == cat) for cat in CAT_ORDER}
    log("%s: %d koin paper dipakai; kurang %s" % (wname, len(chosen), {k: v for k, v in need.items() if v}))
    for cat in CAT_ORDER:
        for cid in POOL.get(cat, []):
            if need[cat] <= 0:
                break
            if try_add(cid, a, b, chosen):
                chosen[cid] = (cat, "substitute"); need[cat] -= 1
        if need[cat] > 0:
            log("  PERINGATAN %s: calon %s habis, kurang %d (diisi cadangan)" % (wname, cat, need[cat]))
    for cid in FALLBACK:
        if len(chosen) >= 50:
            break
        if try_add(cid, a, b, chosen):
            chosen[cid] = (FUNC.get(cid, "Infrastructure/L1-L2"), "substitute (fallback)")
    assert len(chosen) == 50, "%s: hanya %d koin" % (wname, len(chosen))
    for cid, (cat, role) in chosen.items():
        close = paper_close[cid] if role == "paper" else binfo[cid].set_index("date").close
        urows.append(dict(window=wname, coin_id=cid, symbol=(SYM.get(cid) or rows[cid]["symbol"]).upper(), category=cat,
                          role=role, pair=PAIR.get(cid) or rows[cid]["pair"], coverage=round(covers(close, a, b)[1], 4)))
    subs = [(c, v) for c, v in chosen.items() if v[1] != "paper"]
    log("  %s: %d koin, %d pengganti: %s" % (wname, len(chosen), len(subs), ", ".join(
        "%s (%s%s)" % (rows[c]["symbol"], v[0], ", cadangan" if "fallback" in v[1] else "") for c, v in subs)))

pd.DataFrame(rows.values()).to_csv(os.path.join(OUT, "substitute_validation.csv"), index=False)
U = pd.DataFrame(urows)
picked = sorted(set(U[U.role != "paper"].coin_id))
pd.concat([binfo[c].assign(coin_id=c, pair=rows[c]["pair"]) for c in picked])[
    ["date", "coin_id", "pair", "close", "volume"]].to_csv(os.path.join(OUT, "binance_daily_substitutes.csv"), index=False)
U.to_csv(os.path.join(OUT, "window_universe.csv"), index=False)
log(U.groupby(["window", "category"]).size().unstack(fill_value=0).to_string())
log("per jendela: %s | calon diperiksa di Binance: %d, divalidasi ke CoinGecko: %d" % (
    U.groupby("window").size().to_dict(), len(rows), len(vinfo)))
