# -*- coding: utf-8 -*-
"""Jendela rezim (revisi reviewer #2): unduh close harian Binance Vision untuk 50 koin paper dan validasi ke CoinGecko.

2 Nov 2026: menggantikan 1_fetch_yahoo.py (arsip _arsip_yahoo_2Nov/), karena Yahoo Terms of Service 2(d) melarang
pengumpulan data otomatis tanpa izin; Binance Vision memberi data historis dengan lisensi CC BY-NC-SA 4.0 untuk riset
akademik (lihat binance_data.py).
Pasangan = <SIMBOL>USDT. Koin tanpa pasangan USDT di Binance (USDT sendiri, DAI, FRAX, LEO, OKB, CRO) tidak bisa dipakai
dan slotnya diisi koin pengganti (1b_substitutes.py).
Validasi: tiap deret dibandingkan dengan data CoinGecko paper pada 400 hari jendela utama + robustness
(13 Jun 2025 - 17 Jul 2026), aturan sama dengan versi Yahoo (binance_data.validate). Deret yang gagal tidak dipakai.

Output: 2_Dataset/regime/binance_daily.csv (date, coin_id, pair, close, volume), binance_validation.csv
"""
import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binance_data import FT, OUT, fetch, validate  # noqa: E402

os.makedirs(OUT, exist_ok=True)
UNI = pd.read_csv(os.path.join(FT, "2_Dataset", "coin_universe.csv"))
main = pd.read_csv(os.path.join(FT, "2_Dataset", "market_data_with_tvl.csv"), parse_dates=["date"])
w1 = pd.read_csv(os.path.join(FT, "6_Robustness_W1", "market_data_with_tvl.csv"), parse_dates=["date"])
ref = pd.concat([main, w1]).drop_duplicates(["date", "coin_id"])
rows, val = [], []
for r in UNI.itertuples():
    pair = r.symbol.upper() + "USDT"
    df = fetch(pair)
    if df is None:
        print("%-26s %-11s tidak ada di Binance" % (r.coin_id, pair))
        val.append(dict(coin_id=r.coin_id, pair=pair, valid=False, note="tidak ada pasangan USDT di Binance"))
        continue
    n, ratio, rc, ok = validate(df, ref[ref.coin_id == r.coin_id], r.category == "Stablecoin")
    df["coin_id"], df["pair"] = r.coin_id, pair
    rows.append(df)
    val.append(dict(coin_id=r.coin_id, pair=pair, first_date=df.date.min().date(), last_date=df.date.max().date(),
                    overlap_days=n, median_price_ratio=round(ratio, 4), logret_corr=round(rc, 4), valid=ok,
                    note="" if ok else "gagal validasi"))
    print("%-26s %-11s %s..%s  n=%3d  rasio=%.4f  r=%.4f  %s" % (r.coin_id, pair, df.date.min().date(), df.date.max().date(),
                                                                 n, ratio, rc, "OK" if ok else "GAGAL"))
pd.concat(rows)[["date", "coin_id", "pair", "close", "volume"]].to_csv(os.path.join(OUT, "binance_daily.csv"), index=False)
V = pd.DataFrame(val)
V.to_csv(os.path.join(OUT, "binance_validation.csv"), index=False)
print("valid: %d / %d (ada di Binance: %d)" % (V.valid.sum(), len(V), V.pair.isin(pd.concat(rows).pair).sum()))
