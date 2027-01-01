# -*- coding: utf-8 -*-
"""LANGKAH 3 — Tarik TVL DefiLlama utk 10 koin DeFi dan merge ke market_data_with_tvl.csv.

Input : 2_Dataset/market_data_with_tvl.csv (kolom tvl_usd kosong dari Langkah 2)
Output: file yang sama, kolom tvl_usd/defillama_slug/tvl_source_url terisi utk 10 koin DeFi.
Slug identik dengan yang dipakai run pre-thesis (defillama_tvl_summary.csv W1).
Dieksekusi 17 Juli 2026; TVL penuh 365/365 hari utk ke-10 koin.
"""
import urllib.request, ssl, json, time, datetime as dt, os, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '..', '2_Dataset', 'market_data_with_tvl.csv')

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

SLUGS = {
    'uniswap': 'uniswap',
    'aave': 'aave-v3',
    'curve-dao-token': 'curve-dex',
    'maker': 'makerdao',
    'compound-governance-token': 'compound-finance',
    'lido-dao': 'lido',
    'pancakeswap-token': 'pancakeswap',
    'havven': 'synthetix',
    'sushi': 'sushiswap',
    '1inch': '1inch',
}


def fetch_tvl(slug):
    req = urllib.request.Request(f"https://api.llama.fi/protocol/{slug}",
                                 headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
        j = json.loads(r.read().decode())
    out = {}
    for p in j.get('tvl', []):
        d = dt.datetime.utcfromtimestamp(p['date']).strftime('%Y-%m-%d')
        out[d] = float(p['totalLiquidityUSD'])  # simpan nilai terakhir per tanggal
    return out


def main():
    backup = CSV.replace('.csv', '_backup_notvl.csv')
    if not os.path.exists(backup):
        shutil.copy(CSV, backup)
    df = pd.read_csv(CSV)
    df['tvl_usd'] = df['tvl_usd'].astype('float64')
    df['defillama_slug'] = df['defillama_slug'].astype('object')
    df['tvl_source_url'] = df['tvl_source_url'].astype('object')
    print(f"CSV: {len(df)} baris")
    for cid, slug in SLUGS.items():
        try:
            tvl = fetch_tvl(slug)
            mask = df['coin_id'] == cid
            vals = df.loc[mask, 'date'].map(tvl)
            df.loc[mask, 'tvl_usd'] = vals.values
            df.loc[mask, 'defillama_slug'] = slug
            df.loc[mask, 'tvl_source_url'] = f"https://api.llama.fi/protocol/{slug}"
            print(f"  {cid:<28} slug={slug:<18} cocok {vals.notna().sum()}/365 hari | median ${pd.Series(vals).median():,.0f}")
        except Exception as e:
            print(f"  {cid}: GAGAL {type(e).__name__} {str(e)[:70]}")
        time.sleep(1.5)
    df.to_csv(CSV, index=False)
    print(f"tersimpan -> {CSV}")


if __name__ == '__main__':
    main()
