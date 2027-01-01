# -*- coding: utf-8 -*-
# LANGKAH 8 — Data dashboard (Mode 2). Adaptasi build_analysis.py pre-thesis:
# COINS -> 50 koin (POL), cache BEKU W2, output -> 7_Dashboard/. Metode identik dgn
# pipeline utk metrik headline (hierarchical average, band 10%) sehingga angka dashboard
# konsisten dgn paper. Dieksekusi 28 Jul 2026.
"""
build_analysis.py
=================
Standalone pipeline yang membaca crypto_cache.json (atau fetch baru dari CoinGecko),
lalu menghasilkan analysis_output.json yang siap di-load oleh dashboard.html.

Jalankan: python build_analysis.py
"""
import os, json, time, sys, io, math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import silhouette_score
from tslearn.metrics import cdist_dtw

# UTF-8 friendly output
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH    = os.path.join(HERE, 'crypto_cache.json')  # cache BEKU W2 (identik dataset paper)
OUTPUT_PATH   = os.path.join(HERE, '..', '7_Dashboard', 'analysis_output.json')
OUTPUT_JS_PATH= os.path.join(HERE, '..', '7_Dashboard', 'analysis_output.js')   # wrapper supaya bisa dipakai via file://

DAYS = 365

# Match dashboard.html COINS list
COINS = [
    'bitcoin','ethereum','solana','binancecoin','ripple','cardano','avalanche-2','polkadot','tron','the-open-network',
    'uniswap','aave','curve-dao-token','maker','compound-governance-token','lido-dao','pancakeswap-token','havven','sushi','1inch',
    'chainlink','the-graph','arbitrum','optimism','polygon-ecosystem-token','near','cosmos','algorand',
    'dai','usd-coin','tether','true-usd','frax',
    'dogecoin','shiba-inu','pepe','bonk','dogwifcoin','floki',
    'leo-token','okb','crypto-com-chain','gala','axie-infinity','immutable-x',
    'monero','zcash','litecoin','bitcoin-cash','filecoin',
]

# ----------------------------------------------------------------------
# 1. Load cache + opsional fetch coin yang belum ada
# ----------------------------------------------------------------------
def load_cache():
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_cache(c):
    with open(CACHE_PATH, 'w', encoding='utf-8') as f:
        json.dump(c, f)

def fetch_coin(cid, days=DAYS, retries=2, delay=4):
    # Disable SSL verify supaya nggak kena cert error di Windows corp env.
    # Akademis-only, low risk.
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    url = f'https://api.coingecko.com/api/v3/coins/{cid}/market_chart'
    for attempt in range(retries):
        try:
            r = requests.get(url, params={'vs_currency':'usd','days':days,'interval':'daily'}, timeout=20, verify=False)
            if r.status_code == 200:
                j = r.json()
                if not j.get('prices'): return None
                # Normalize to per-day dicts
                rows = []
                prices = j['prices']
                vols   = {int(t/86400000): v for t,v in j.get('total_volumes', [])}
                mcaps  = {int(t/86400000): v for t,v in j.get('market_caps',   [])}
                for t, p in prices:
                    d = int(t/86400000)
                    rows.append({
                        'date':  datetime.fromtimestamp(t/1000, tz=timezone.utc).strftime('%Y-%m-%d'),
                        'ts':    int(t),
                        'price': float(p),
                        'volume': float(vols.get(d, 0)),
                        'mcap':   float(mcaps.get(d, 0)),
                    })
                return rows
            elif r.status_code == 429:
                print(f'  [429] rate-limit untuk {cid}, tunggu {delay*2}s')
                time.sleep(delay*2)
        except Exception as e:
            print(f'  err {cid}: {e}')
        time.sleep(delay)
    return None

def maybe_fetch_more(cache, target_coins, max_to_fetch=45, base_delay=3):
    """Fetch coin yang belum ada di cache, dibatasi supaya nggak terlalu lama."""
    missing = [c for c in target_coins if c not in cache]
    if not missing:
        print('Cache sudah lengkap.')
        return cache
    print(f'Cache punya {len(cache)} coin, kurang {len(missing)}.')
    fetch_list = missing[:max_to_fetch]
    print(f'Mencoba fetch tambahan {len(fetch_list)} coin (delay {base_delay}s antar request)...')
    delay = base_delay
    for i, c in enumerate(fetch_list, 1):
        print(f'  [{i}/{len(fetch_list)}] fetch {c}...')
        rows = fetch_coin(c, delay=delay)
        if rows and len(rows) >= 30:
            cache[c] = rows
            print(f'     OK ({len(rows)} hari)')
            save_cache(cache)  # save incrementally
        else:
            print(f'     gagal — skip')
            delay = min(delay + 2, 10)  # backoff progresif
        time.sleep(delay)
    return cache

# ----------------------------------------------------------------------
# 2. Build panel
# ----------------------------------------------------------------------
def build_panels(raw, min_days=300):
    """Build aligned panels. Drop coin yang punya time series jauh lebih pendek
    supaya tidak memotong common range terlalu pendek."""
    by_coin = {}
    for c, rows in raw.items():
        if len(rows) < min_days: continue
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'])
        df = df.drop_duplicates(subset=['date'], keep='last')
        df = df.set_index('date').sort_index()
        # Skip jika ada harga nol/negatif
        if (df['price'].fillna(0) <= 0).any():
            df = df[df['price'] > 0]
        if len(df) < min_days: continue
        by_coin[c] = df

    if len(by_coin) < 3:
        # Relax kalau dataset kecil
        return build_panels(raw, min_days=max(30, min_days // 2))

    # Pakai range maksimum yang mencakup mayoritas coin
    common_dates = None
    for c, df in by_coin.items():
        idx = set(df.index)
        common_dates = idx if common_dates is None else (common_dates & idx)
    dates = sorted(common_dates)
    if len(dates) < min_days * 0.8:
        print(f'  [warn] common range hanya {len(dates)} hari; drop coin terpendek...')
        # Drop the shortest coins until we get reasonable common range
        lens = sorted([(len(df), c) for c, df in by_coin.items()])
        # remove the shortest one and retry
        for _, c in lens[:max(1, len(lens) // 4)]:
            del by_coin[c]
        common_dates = None
        for c, df in by_coin.items():
            idx = set(df.index)
            common_dates = idx if common_dates is None else (common_dates & idx)
        dates = sorted(common_dates)

    if len(dates) < 30:
        raise RuntimeError(f'Common dates too few: {len(dates)}')

    P, V, M = {}, {}, {}
    for c, df in by_coin.items():
        df2 = df.reindex(dates)
        prices = df2['price'].astype(float).ffill().bfill()
        # Replace 0 dengan NaN, lalu ffill (untuk antisipasi)
        prices = prices.replace(0, np.nan).ffill().bfill()
        P[c] = prices.tolist()
        V[c] = df2['volume'].astype(float).fillna(0).tolist()
        M[c] = df2['mcap'].astype(float).fillna(0).tolist()
    return list(by_coin.keys()), [d.strftime('%Y-%m-%d') for d in dates], P, V, M

# ----------------------------------------------------------------------
# 3. Returns & Z-norm
# ----------------------------------------------------------------------
def log_returns(prices):
    p = np.array(prices, dtype=float)
    # Replace 0/neg with previous valid value
    for i in range(len(p)):
        if not np.isfinite(p[i]) or p[i] <= 0:
            p[i] = p[i-1] if i > 0 else 1.0
    r = np.log(p[1:] / p[:-1])
    r = np.where(np.isfinite(r), r, 0.0)
    return r

def znorm(arr):
    arr = np.asarray(arr, dtype=float)
    m, s = arr.mean(), arr.std()
    return (arr - m) / (s if s > 1e-12 else 1.0)

# ----------------------------------------------------------------------
# 4. Clustering helpers
# ----------------------------------------------------------------------
def hcluster_from_D(D, k):
    D = np.asarray(D, dtype=float)
    # Replace NaN/Inf with finite values (max + small noise)
    finite = D[np.isfinite(D)]
    fill = finite.max() * 1.1 if finite.size > 0 else 1.0
    D = np.where(np.isfinite(D), D, fill)
    np.fill_diagonal(D, 0)
    # Symmetrize
    D = (D + D.T) / 2
    cond = squareform(D, checks=False)
    Z = linkage(cond, method='average')
    return fcluster(Z, t=k, criterion='maxclust') - 1  # 0-indexed

def best_k_silhouette(D, kmin=2, kmax=6):
    D = np.asarray(D, dtype=float)
    finite = D[np.isfinite(D)]
    fill = finite.max() * 1.1 if finite.size > 0 else 1.0
    D = np.where(np.isfinite(D), D, fill)
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2

    best_k, best_s, best_lab = kmin, -1.0, None
    out = []
    n = D.shape[0]
    for k in range(kmin, min(kmax, n-1) + 1):
        lab = hcluster_from_D(D, k)
        if len(set(lab)) < 2: continue
        try:
            s = silhouette_score(D, lab, metric='precomputed')
        except Exception:
            continue
        out.append((k, s))
        if s > best_s:
            best_s, best_k, best_lab = float(s), int(k), lab
    return best_k, best_s, best_lab, out

# ----------------------------------------------------------------------
# 5. Deep metrics per coin
# ----------------------------------------------------------------------
def deep_metrics(p, v, btc_returns=None, n_days_year=365):
    p = np.asarray(p, dtype=float)
    v = np.asarray(v, dtype=float)
    r = p[1:] / p[:-1] - 1
    mean_r = r.mean()
    std_r  = r.std()
    vol_a  = std_r * np.sqrt(n_days_year)

    # max drawdown rolling 30d (matches notebook & dashboard JS)
    dd_min = 0.0; dd_idx = 0
    for i in range(len(p)):
        lo = max(0, i - 30)
        mx = p[lo:i+1].max()
        d  = (p[i] - mx) / mx if mx > 0 else 0
        if d < dd_min:
            dd_min = float(d); dd_idx = i

    # recovery days
    recovery = None
    if dd_idx < len(p) - 1:
        peak = p[max(0,dd_idx-30):dd_idx+1].max()
        for i in range(dd_idx+1, len(p)):
            if p[i] >= peak:
                recovery = int(i - dd_idx); break

    sharpe = float((mean_r * n_days_year - 0.05) / max(vol_a, 1e-9))
    beta = None; corr = None
    if btc_returns is not None and len(btc_returns) == len(r):
        mb = btc_returns.mean()
        cov = ((r - mean_r) * (btc_returns - mb)).sum() / len(r)
        var = ((btc_returns - mb) ** 2).sum() / len(r)
        vra = ((r - mean_r) ** 2).sum() / len(r)
        beta = float(cov / var) if var > 1e-12 else None
        corr = float(cov / math.sqrt(vra * var)) if vra > 0 and var > 0 else None

    # volume burst max
    if v.std() > 1e-12:
        vz = float(np.max(np.abs((v - v.mean()) / v.std())))
    else:
        vz = 0.0
    liq24 = float(v[-30:].mean()) if len(v) >= 1 else 0.0

    risk_vol   = min(vol_a, 2.0) / 2.0
    risk_dd    = min(abs(dd_min), 0.9) / 0.9
    risk_burst = min(vz / 5.0, 1.0)
    risk = float(max(0.0, min(1.0, 0.4*risk_vol + 0.4*risk_dd + 0.2*risk_burst)))

    return {
        'last_price': float(p[-1]),
        'total_return_pct': float((p[-1] / p[0] - 1.0) * 100),
        'vol_annual': float(vol_a),
        'max_drawdown_pct': float(dd_min * 100),
        'recovery_days': recovery,
        'sharpe': sharpe,
        'beta': beta,
        'corr_btc': corr,
        'volume_burst_z': vz,
        'liquidity_24h': liq24,
        'risk': risk,
        'risk_components': {'vol': float(risk_vol), 'dd': float(risk_dd), 'burst': float(risk_burst)},
    }, r

# ----------------------------------------------------------------------
# 6. DTW Nearest-Neighbor forecast
# ----------------------------------------------------------------------
def dtw_1d(a, b, w):
    n, m = len(a), len(b)
    w = max(w, abs(n - m))
    INF = 1e18
    D = np.full((n+1, m+1), INF)
    D[0, 0] = 0
    for i in range(1, n+1):
        lo = max(1, i-w); hi = min(m, i+w)
        for j in range(lo, hi+1):
            c = a[i-1] - b[j-1]
            D[i, j] = c*c + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
    return math.sqrt(D[n, m])

def dtw_forecast(returns, lookback=30, horizon=7, k=5):
    n = len(returns)
    if n < lookback + horizon + 30:
        return None
    query = znorm(returns[-lookback:])
    cands = []
    band = max(3, int(0.1 * lookback))
    for i in range(0, n - lookback - horizon):
        seg = znorm(returns[i:i+lookback])
        d   = dtw_1d(query, seg, band)
        fut = returns[i+lookback:i+lookback+horizon]
        cands.append((d, list(map(float, fut))))
    cands.sort(key=lambda x: x[0])
    top = cands[:k]
    forecast = [0.0]*horizon; lo=[0.0]*horizon; hi=[0.0]*horizon
    for h in range(horizon):
        vals = sorted(t[1][h] for t in top)
        forecast[h] = float(np.mean(vals))
        lo[h] = float(vals[int(len(vals)*0.1)])
        hi[h] = float(vals[max(0, math.ceil(len(vals)*0.9)-1)])

    # backtest directional accuracy
    correct = total = 0
    for trial in range(min(50, len(cands)-k)):
        test = cands[trial]
        subset = cands[trial+1: trial+1+k]
        if len(subset) < k: break
        pred_dir = np.sign(sum(s[1][0] for s in subset))
        actual_dir = np.sign(test[1][0])
        if pred_dir == actual_dir and pred_dir != 0:
            correct += 1
        total += 1
    dir_acc = correct/total if total else 0.0
    return {'forecast': forecast, 'lo': lo, 'hi': hi, 'dirAcc': float(dir_acc),
            'neighbors': [{'i': 0, 'd': float(t[0])} for t in top]}

# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    print('=== Build analysis_output.json ===')
    cache = load_cache()
    print(f'Cache awal: {len(cache)} coin')

    # Try fetch more (silent if rate-limit)
    try:
        cache = maybe_fetch_more(cache, COINS, max_to_fetch=45)
    except Exception as e:
        print('Fetch tambahan gagal (lanjut pakai cache):', e)

    labels, dates, P_dict, V_dict, M_dict = build_panels(cache)
    n = len(labels); T = len(dates)
    print(f'Pakai {n} coin, {T} hari ({dates[0]} -> {dates[-1]})')

    # ---- Returns ----
    R = {c: log_returns(P_dict[c]) for c in labels}
    Tret = min(len(R[c]) for c in labels)
    R = {c: R[c][-Tret:] for c in labels}

    # Z-norm matrix (n, Tret)
    Zret = np.stack([znorm(R[c]) for c in labels])  # (n, Tret)
    band = max(5, int(0.1 * Tret))
    print(f'DTW band = {band}, Tret = {Tret}')

    # ---- Distance matrices ----
    print('Hitung DTW distance matrix...')
    D_dtw  = cdist_dtw(Zret, global_constraint='sakoe_chiba', sakoe_chiba_radius=band)
    print('Hitung Euclidean + Pearson...')
    D_eucl = squareform(pdist(Zret, metric='euclidean'))
    Cmat   = np.corrcoef(Zret)
    D_pear = 1 - Cmat

    # ---- Best K via DTW silhouette ----
    print('Pilih K terbaik...')
    best_k, best_s, best_lab, dtw_scores = best_k_silhouette(D_dtw, 2, 6)
    print(f'  Best K = {best_k}, silhouette = {best_s:.3f}')

    baseline = []
    for k, s in dtw_scores:
        baseline.append({'metric': 'DTW', 'k': int(k), 'silhouette': float(s)})
    for k, s in best_k_silhouette(D_eucl, 2, 6)[3]:
        baseline.append({'metric': 'Euclidean', 'k': int(k), 'silhouette': float(s)})
    for k, s in best_k_silhouette(D_pear, 2, 6)[3]:
        baseline.append({'metric': 'Pearson(1-r)', 'k': int(k), 'silhouette': float(s)})

    # ---- Horizon clustering ----
    print('Multi-horizon clustering...')
    horizon = {}
    for name, w in [('7d', 7), ('30d', 30), ('90d', 90), ('full', Tret)]:
        if w < 5 or w > Tret:
            w = min(max(5, w), Tret)
        Zw = np.stack([znorm(R[c][-w:]) for c in labels])
        if Zw.shape[1] < 5:
            horizon[name] = {c: None for c in labels}; continue
        bw = max(2, int(0.1 * Zw.shape[1]))
        Dw = cdist_dtw(Zw, global_constraint='sakoe_chiba', sakoe_chiba_radius=bw)
        lab = hcluster_from_D(Dw, best_k)
        horizon[name] = {labels[i]: int(lab[i]) for i in range(n)}

    # ---- Deep metrics per coin ----
    print('Metrik mendalam...')
    btc_returns = np.array(R['bitcoin']) if 'bitcoin' in R else None
    metrics = {}; coin_returns_full = {}
    for c in labels:
        m, ret_arr = deep_metrics(P_dict[c], V_dict[c], btc_returns=btc_returns)
        metrics[c] = m
        coin_returns_full[c] = ret_arr

    # ---- Cluster summary ----
    summary = []
    for k in range(best_k):
        members = [labels[i] for i in range(n) if best_lab[i] == k]
        if not members: continue
        summary.append({
            'cluster_id': int(k),
            'members': members,
            'mean_volatility': float(np.mean([metrics[m]['vol_annual'] for m in members])),
            'mean_return_pct': float(np.mean([metrics[m]['total_return_pct'] for m in members])),
            'avg_risk_score':  float(np.mean([metrics[m]['risk'] for m in members])),
            'avg_max_drawdown':float(np.mean([metrics[m]['max_drawdown_pct'] for m in members])),
            'avg_sharpe':      float(np.mean([metrics[m]['sharpe'] for m in members])),
        })

    # ---- DTW-NN predictions ----
    print('Prediksi DTW-NN 7-hari...')
    predictions = {}
    for c in labels:
        try:
            pred = dtw_forecast(coin_returns_full[c])
        except Exception as e:
            print(f'  pred {c}: {e}'); pred = None
        predictions[c] = pred if pred else {'forecast':[], 'lo':[], 'hi':[], 'dirAcc':0.0, 'neighbors':[]}

    # ---- Build export ----
    export = {
        'generated_at': datetime.utcnow().isoformat(),
        'window_days': DAYS,
        'best_k': int(best_k),
        'silhouette_dtw': float(best_s),
        'baseline_comparison': baseline,
        'coins': labels,
        'clusters_kmeans': {labels[i]: int(best_lab[i]) for i in range(n)},
        'horizon': horizon,
        'risk_scores': {c: float(metrics[c]['risk']) for c in labels},
        'metrics': {c: {
            'risk': float(metrics[c]['risk']),
            'vol_annual': float(metrics[c]['vol_annual']),
            'total_return_pct': float(metrics[c]['total_return_pct']),
            'max_drawdown_pct': float(metrics[c]['max_drawdown_pct']),
            'max_dd_pct': float(metrics[c]['max_drawdown_pct']),
            'last_price': float(metrics[c]['last_price']),
            'sharpe': float(metrics[c]['sharpe']),
            'beta': metrics[c]['beta'],
            'corr_btc': metrics[c]['corr_btc'],
            'recovery_days': metrics[c]['recovery_days'],
            'volume_burst_z': float(metrics[c]['volume_burst_z']),
            'liquidity_24h': float(metrics[c]['liquidity_24h']),
            'risk_components': metrics[c]['risk_components'],
        } for c in labels},
        'cluster_summary': summary,
        'predictions': predictions,
        'price_series':  {c: P_dict[c] for c in labels},
        'volume_series': {c: V_dict[c] for c in labels},
        'mcap_series':   {c: M_dict[c] for c in labels},
        'dates_price': dates,
        'ai_coin_advice': {},  # placeholder — diisi notebook kalau ANTHROPIC_API_KEY tersedia
        'tvl': {},
    }
    # Injeksi composite score PIPELINE — dashboard memprioritaskan STATE.composite bila ada,
    # sehingga ranking demo identik dengan Tabel VII paper (bukan formula klien yang sederhana).
    try:
        import csv as _csv
        _cp = os.path.join(HERE, '..', '4_Results', 'analysis_results', 'composite_score.csv')
        with open(_cp, encoding='utf-8') as _f:
            export['composite_score'] = {r['coin_id']: float(r['composite_score']) for r in _csv.DictReader(_f)}
        export['composite_source'] = 'crypto_dtw_pipeline (composite_score.csv) — identik Tabel VII paper'
        print(f"composite pipeline diinjeksi: {len(export['composite_score'])} koin")
    except Exception as _e:
        print('composite pipeline tak ditemukan; dashboard akan pakai formula klien:', _e)

    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(export, f)
    # Versi .js untuk dashboard yang dibuka via file:// (bypass fetch CORS).
    with open(OUTPUT_JS_PATH, 'w', encoding='utf-8') as f:
        f.write('window.__ANALYSIS_DATA = ')
        json.dump(export, f)
        f.write(';\n')
    print(f'\nSaved -> {OUTPUT_PATH}  ({os.path.getsize(OUTPUT_PATH)/1024:.1f} KB)')
    print(f'Saved -> {OUTPUT_JS_PATH} ({os.path.getsize(OUTPUT_JS_PATH)/1024:.1f} KB)')
    print(f'Coins = {n}, K = {best_k}, silhouette = {best_s:.3f}')

if __name__ == '__main__':
    main()
