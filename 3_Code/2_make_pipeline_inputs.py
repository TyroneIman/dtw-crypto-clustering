# -*- coding: utf-8 -*-
"""LANGKAH 2 — Konversi cache mentah -> input pipeline (format long CSV + universe).

Input : 2_Dataset/crypto_cache_v2_pol.json  (hasil Langkah 1, BEKU)
Output: 2_Dataset/market_data_with_tvl.csv  (kolom tvl_usd masih kosong; diisi Langkah 3)
        2_Dataset/coin_universe.csv         (50 koin, 7 kategori; POL menggantikan MATIC)
"""
import json, os, csv, datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, '..', '2_Dataset', 'crypto_cache_v2_pol.json')
OUT_CSV = os.path.join(HERE, '..', '2_Dataset', 'market_data_with_tvl.csv')
OUT_UNI = os.path.join(HERE, '..', '2_Dataset', 'coin_universe.csv')

# (symbol, coin_id, coin_name, category) — identik dgn universe pre-thesis,
# kecuali MATIC/matic-network -> POL/polygon-ecosystem-token (kategori sama).
UNIVERSE = [
    ("BTC","bitcoin","Bitcoin","Large-Cap"),
    ("ETH","ethereum","Ethereum","Large-Cap"),
    ("SOL","solana","Solana","Large-Cap"),
    ("BNB","binancecoin","BNB","Large-Cap"),
    ("XRP","ripple","XRP","Large-Cap"),
    ("ADA","cardano","Cardano","Large-Cap"),
    ("AVAX","avalanche-2","Avalanche","Large-Cap"),
    ("DOT","polkadot","Polkadot","Large-Cap"),
    ("TRX","tron","TRON","Large-Cap"),
    ("TON","the-open-network","Toncoin","Large-Cap"),
    ("UNI","uniswap","Uniswap","DeFi"),
    ("AAVE","aave","Aave","DeFi"),
    ("CRV","curve-dao-token","Curve DAO Token","DeFi"),
    ("MKR","maker","Maker","DeFi"),
    ("COMP","compound-governance-token","Compound","DeFi"),
    ("LDO","lido-dao","Lido DAO","DeFi"),
    ("CAKE","pancakeswap-token","PancakeSwap","DeFi"),
    ("SNX","havven","Synthetix","DeFi"),
    ("SUSHI","sushi","Sushi","DeFi"),
    ("1INCH","1inch","1inch","DeFi"),
    ("LINK","chainlink","Chainlink","Infrastructure/L1-L2"),
    ("GRT","the-graph","The Graph","Infrastructure/L1-L2"),
    ("ARB","arbitrum","Arbitrum","Infrastructure/L1-L2"),
    ("OP","optimism","Optimism","Infrastructure/L1-L2"),
    ("POL","polygon-ecosystem-token","Polygon Ecosystem Token","Infrastructure/L1-L2"),
    ("NEAR","near","NEAR Protocol","Infrastructure/L1-L2"),
    ("ATOM","cosmos","Cosmos Hub","Infrastructure/L1-L2"),
    ("ALGO","algorand","Algorand","Infrastructure/L1-L2"),
    ("DAI","dai","Dai","Stablecoin"),
    ("USDC","usd-coin","USDC","Stablecoin"),
    ("USDT","tether","Tether","Stablecoin"),
    ("TUSD","true-usd","TrueUSD","Stablecoin"),
    ("FRAX","frax","Frax","Stablecoin"),
    ("DOGE","dogecoin","Dogecoin","Meme"),
    ("SHIB","shiba-inu","Shiba Inu","Meme"),
    ("PEPE","pepe","Pepe","Meme"),
    ("BONK","bonk","Bonk","Meme"),
    ("WIF","dogwifcoin","dogwifhat","Meme"),
    ("FLOKI","floki","FLOKI","Meme"),
    ("LEO","leo-token","LEO Token","Exchange/GameFi"),
    ("OKB","okb","OKB","Exchange/GameFi"),
    ("CRO","crypto-com-chain","Cronos","Exchange/GameFi"),
    ("GALA","gala","Gala","Exchange/GameFi"),
    ("AXS","axie-infinity","Axie Infinity","Exchange/GameFi"),
    ("IMX","immutable-x","Immutable","Exchange/GameFi"),
    ("XMR","monero","Monero","Privacy/Pay/Storage"),
    ("ZEC","zcash","Zcash","Privacy/Pay/Storage"),
    ("LTC","litecoin","Litecoin","Privacy/Pay/Storage"),
    ("BCH","bitcoin-cash","Bitcoin Cash","Privacy/Pay/Storage"),
    ("FIL","filecoin","Filecoin","Privacy/Pay/Storage"),
]


def main():
    cache = json.load(open(CACHE, encoding='utf-8'))
    print(f"cache: {len(cache)} koin")

    with open(OUT_UNI, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["symbol","coin_id","coin_name","category","source"])
        for sym, cid, name, cat in UNIVERSE:
            w.writerow([sym, cid, name, cat, "CoinGecko"])
    print(f"tulis {OUT_UNI} ({len(UNIVERSE)} koin)")

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date","coin_id","symbol","coin_name","category","price_usd",
                    "market_cap_usd","volume_usd","tvl_usd","defillama_slug",
                    "source_url","tvl_source_url","downloaded_at_utc"])
        for sym, cid, name, cat in UNIVERSE:
            rows = cache.get(cid)
            if not rows:
                print(f"  !! TIDAK ADA di cache: {cid}")
                continue
            url = (f"https://api.coingecko.com/api/v3/coins/{cid}/market_chart"
                   f"?vs_currency=usd&days=365")
            for r in rows:
                w.writerow([r["date"], cid, sym, name, cat, r["price"],
                            r["mcap"], r["volume"], "", "", url, "", now])
                n += 1
    print(f"tulis {OUT_CSV} ({n} baris)")
    dates = sorted({r["date"] for rows in cache.values() for r in rows})
    print(f"window: {dates[0]} .. {dates[-1]} ({len(dates)} tanggal unik)")


if __name__ == "__main__":
    main()
