# -*- coding: utf-8 -*-
"""Akses data harian Binance Vision untuk jendela rezim (2 Nov 2026; menggantikan Yahoo Finance).

Lisensi data: Binance Vision Dataset Terms v1.0 (26 Agu 2026) - data historis gratis dengan lisensi CC BY-NC-SA 4.0;
riset akademik dan proyek open-source non-komersial diizinkan (pasal 4.1); turunan yang dibagikan ulang wajib
beratribusi "Binance Vision" dan berlisensi CC BY-NC-SA 4.0 (pasal 4.5); batas laju dan protokol unduh dipatuhi (pasal 7).
Yahoo tidak dipakai lagi karena Yahoo Terms of Service 2(d) melarang pengumpulan data otomatis tanpa izin.

Sumber: berkas bulanan kline 1d pasangan spot <SIMBOL>USDT di https://data.binance.vision (harga dalam USDT).
Konvensi tanggal: close hari d (UTC) = harga pukul 00.00 UTC hari d+1 di CoinGecko, jadi tanggal digeser +1 hari
(konvensi yang sama dengan data paper).
"""
import io
import os
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(FT, "2_Dataset", "regime")
BASE = "https://data.binance.vision/data/spot/monthly/klines/{s}/1d/{s}-1d-{m}.zip"
MONTHS = [str(p) for p in pd.period_range("2021-06", "2026-09", freq="M")]
FIRST, LAST = pd.Timestamp("2021-06-02"), pd.Timestamp("2026-10-01")
UA = {"User-Agent": "Mozilla/5.0 (academic research; DTW crypto clustering)"}
WORKERS = 4                    # unduhan paralel yang sopan (pasal 7: tidak mengakali batas laju)


def _month(sym, m):
    url = BASE.format(s=sym, m=m)
    for k in range(4):
        try:
            raw = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                df = pd.read_csv(z.open(z.namelist()[0]), header=None)
            if not str(df.iloc[0, 0]).isdigit():         # sebagian berkas memakai baris judul
                df = df.iloc[1:]
            ts = df[0].astype("int64")
            ts = np.where(ts > 10 ** 14, ts // 1000, ts)     # spot sejak 1 Jan 2025 dalam mikrodetik
            return pd.DataFrame({"date": pd.to_datetime(ts, unit="ms").normalize() + pd.Timedelta(days=1),
                                 "close": df[4].astype(float).to_numpy(), "volume": df[5].astype(float).to_numpy()})
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 + 3 * k)
        except Exception:
            time.sleep(3 + 3 * k)
    raise RuntimeError("%s %s: gagal diunduh" % (sym, m))


def fetch(sym):
    """Close harian Binance <sym> (mis. BTCUSDT) Jun 2021 - Sep 2026, tanggal sudah digeser +1; None bila tidak ada."""
    with ThreadPoolExecutor(WORKERS) as ex:
        parts = [p for p in ex.map(lambda m: _month(sym, m), MONTHS) if p is not None]
    if not parts:
        return None
    df = pd.concat(parts).drop_duplicates("date", keep="last").sort_values("date")
    df = df[(df.date >= FIRST) & (df.date <= LAST) & (df.close > 0)]
    return df.reset_index(drop=True) if len(df) else None


def validate(close_df, ref_df, stable, start=None):
    """Aturan validasi yang SAMA dengan versi Yahoo: stablecoin |rasio median - 1| < 0,5%; koin lain |rasio - 1| < 2% dan
    korelasi log-return harian >= 0,95. ref_df: kolom date, price_usd (CoinGecko)."""
    g = ref_df[["date", "price_usd"]].merge(close_df[["date", "close"]], on="date")
    g = g[(g.price_usd > 0) & (g.close > 0)]
    if start is not None:
        g = g[g.date >= start]
    g = g.sort_values("date")
    ratio = float(np.median(g.close / g.price_usd)) if len(g) else np.nan
    rc = float(np.corrcoef(np.diff(np.log(g.price_usd)), np.diff(np.log(g.close)))[0, 1]) if len(g) > 30 else np.nan
    ok = len(g) > 30 and ((abs(ratio - 1) < 0.005) if stable else (abs(ratio - 1) < 0.02 and rc >= 0.95))
    return len(g), ratio, rc, bool(ok)


def covers(close_by_date, a, b):
    """Koin masuk jendela bila harganya ada pada hari pertama DAN terakhir jendela (rentang panel tidak terpotong) serta
    mencakup >= 90% hari jendela (gerbang cakupan pipeline paper)."""
    days = pd.date_range(a, b, freq="D")
    s = close_by_date.reindex(days)
    cov = float((s > 0).sum() / len(days))
    return bool(s.iloc[0] > 0 and s.iloc[-1] > 0 and cov >= 0.90), cov
