# -*- coding: utf-8 -*-
"""LANGKAH 1 — Pengambilan data harga/volume/mcap 50 koin dari CoinGecko (365 hari).

Output: crypto_cache_v2_pol.json  (di 2_Dataset/ — cache BEKU yang dipakai seluruh skripsi).
Dijalankan 17 Juli 2026 -> window 18 Jul 2025 – 17 Jul 2026. Menjalankan ulang script ini
di tanggal lain menghasilkan window BERBEDA — pakai cache beku untuk mereproduksi paper.
"""
import urllib.request, urllib.error, ssl, json, datetime as dt, time, os

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE  # environment lokal memblokir verifikasi cert; data publik non-sensitif

COINS = [
    'bitcoin','ethereum','solana','binancecoin','ripple','cardano','avalanche-2','polkadot','tron','the-open-network',
    'uniswap','aave','curve-dao-token','maker','compound-governance-token','lido-dao','pancakeswap-token','havven','sushi','1inch',
    'chainlink','the-graph','arbitrum','optimism','polygon-ecosystem-token','near','cosmos','algorand',
    'dai','usd-coin','tether','true-usd','frax',
    'dogecoin','shiba-inu','pepe','bonk','dogwifcoin','floki',
    'leo-token','okb','crypto-com-chain','gala','axie-infinity','immutable-x',
    'monero','zcash','litecoin','bitcoin-cash','filecoin',
]

DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '2_Dataset', 'crypto_cache_v2_pol.json')


def fetch(cid, days=365, retries=4):
    url = (f"https://api.coingecko.com/api/v3/coins/{cid}/market_chart"
           f"?vs_currency=usd&days={days}")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
            with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
                j = json.loads(r.read().decode())
            prices = j.get('prices') or []
            if not prices:
                return None
            vols = {int(t / 86400000): v for t, v in j.get('total_volumes', [])}
            mcaps = {int(t / 86400000): v for t, v in j.get('market_caps', [])}
            by_date = {}
            for t, p in prices:
                d = int(t / 86400000)
                date = dt.datetime.utcfromtimestamp(t / 1000).strftime('%Y-%m-%d')
                by_date[date] = {
                    'date': date, 'ts': int(t), 'price': float(p),
                    'volume': float(vols.get(d, 0) or 0), 'mcap': float(mcaps.get(d, 0) or 0),
                }
            return [by_date[k] for k in sorted(by_date)]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(30 * (attempt + 1)); continue
            print(f"  {cid}: HTTP {e.code}"); return None
        except Exception as e:
            print(f"  {cid}: ERR {type(e).__name__} {e}"); time.sleep(10)
    return None


def main():
    cache = {}
    if os.path.exists(DEST):
        try:
            cache = json.load(open(DEST, encoding='utf-8'))
            print(f"resume: {len(cache)} sudah di cache")
        except Exception:
            cache = {}
    todo = [c for c in COINS if c not in cache]
    print(f"fetch {len(todo)} koin")
    for i, cid in enumerate(todo, 1):
        rows = fetch(cid)
        if rows:
            cache[cid] = rows
            print(f"[{i}/{len(todo)}] {cid}: {len(rows)} hari {rows[0]['date']}..{rows[-1]['date']}")
        else:
            print(f"[{i}/{len(todo)}] {cid}: GAGAL")
        with open(DEST, 'w', encoding='utf-8') as f:
            json.dump(cache, f)
        time.sleep(13)  # rate-limit CoinGecko free tier
    print(f"\nSELESAI. {len(cache)}/{len(COINS)} koin -> {DEST}")


if __name__ == '__main__':
    main()
