
"""
Crypto DTW Pipeline
Input files:
- market_data_with_tvl.csv
- coin_universe.csv

DefiLlama TVL integration:
- TVL is not used as the main DTW time series. The DTW pipeline follows the paper by
  using price -> log_return -> z_log_return.
- If tvl_usd is present, TVL is exported as a DeFi liquidity/supporting variable and
  included in the DeFi liquidity component of the composite score.

This script intentionally does NOT generate dummy crypto data.
It stops or flags data quality problems instead of silently filling invalid coins.
"""
from __future__ import annotations

import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, pdist
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def deco(func):
            return func
        return deco

warnings.filterwarnings("ignore")

# =========================
# 0. CONFIG
# =========================
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path(".").resolve()
CWD = Path.cwd().resolve()

# Output stays in the folder where the script is executed.
OUTPUT_DIR = Path("analysis_results")
OUTPUT_DIR.mkdir(exist_ok=True)

# The submission package stores datasets in ../Data Set.
# The script also supports placing CSV files in the same folder as the script.
DATA_CANDIDATE_DIRS = []
for d in [
    CWD,
    SCRIPT_DIR,
    CWD / "Data Set",
    CWD.parent / "Data Set",
    SCRIPT_DIR / "Data Set",
    SCRIPT_DIR.parent / "Data Set",
    CWD / "dataset_tvl_actual",
    SCRIPT_DIR / "dataset_tvl_actual",
]:
    if d not in DATA_CANDIDATE_DIRS:
        DATA_CANDIDATE_DIRS.append(d)

def find_data_file(filename: str) -> Path:
    for d in DATA_CANDIDATE_DIRS:
        p = d / filename
        if p.exists():
            return p
    return DATA_CANDIDATE_DIRS[0] / filename

RAW_FILE = find_data_file("raw_market_data.csv")
RAW_WITH_TVL_FILE = find_data_file("market_data_with_tvl.csv")
if not RAW_WITH_TVL_FILE.exists():
    RAW_WITH_TVL_FILE = find_data_file("raw_market_data_with_tvl.csv")
UNIVERSE_FILE = find_data_file("coin_universe.csv")
DOWNLOAD_REPORT_FILE = find_data_file("download_report.csv")
SOURCE_MANIFEST_FILE = find_data_file("source_manifest.csv")

EXPECTED_DAYS = 365
MIN_COVERAGE_RATIO = 0.90   # coins below this are excluded from modeling and flagged
HORIZONS = [7, 30, 90, 365]
K_RANGE = range(2, 7)
SAKOE_CHIBA_RATIO = 0.10
DTW_NN_QUERY_DAYS = 30
DTW_NN_FORECAST_DAYS = 7
DTW_NN_K = 5
BACKTEST_TRIALS = 50
RISK_FREE_RATE = 0.05  # annualized proxy for Sharpe calculation
RANDOM_STATE = 42


# =========================
# 1. DATA LOADING + VALIDATION
# =========================
def choose_input_raw_file() -> Path:
    """Prefer the CoinGecko+DefiLlama merged file when it exists."""
    if RAW_WITH_TVL_FILE.exists():
        return RAW_WITH_TVL_FILE
    return RAW_FILE


def load_actual_dataset(raw_file: Path | None = None, universe_file: Path = UNIVERSE_FILE) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    if raw_file is None:
        raw_file = choose_input_raw_file()
    if not raw_file.exists():
        raise FileNotFoundError(
            f"No raw dataset found. Put market_data_with_tvl.csv or raw_market_data.csv in the submission package Data Set folder. Looked for: {raw_file}"
        )
    if not universe_file.exists():
        raise FileNotFoundError(f"{universe_file} not found. Put coin_universe.csv in the Data Set folder or beside this script.")

    raw = pd.read_csv(raw_file)
    universe = pd.read_csv(universe_file)

    required_cols = {"date", "coin_id", "symbol", "coin_name", "category", "price_usd", "market_cap_usd", "volume_usd"}
    missing = required_cols.difference(raw.columns)
    if missing:
        raise ValueError(f"{raw_file.name} is missing required columns: {sorted(missing)}")

    raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.normalize()
    for col in ["price_usd", "market_cap_usd", "volume_usd", "tvl_usd"]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.dropna(subset=["date", "coin_id", "price_usd"])
    raw = raw[raw["price_usd"] > 0].copy()

    # CoinGecko daily endpoint can return two records for the current date.
    # Keep the latest row in file order per coin-date to avoid duplicate pivot rows.
    raw["_row_order"] = np.arange(len(raw))
    raw = raw.sort_values(["coin_id", "date", "_row_order"]).drop_duplicates(["coin_id", "date"], keep="last")
    raw = raw.drop(columns=["_row_order"]).sort_values(["coin_id", "date"]).reset_index(drop=True)

    # Attach category/name from universe when available, keeping raw values as fallback.
    uni_cols = [c for c in ["coin_id", "symbol", "coin_name", "category"] if c in universe.columns]
    universe_small = universe[uni_cols].drop_duplicates("coin_id")
    raw = raw.merge(universe_small, on="coin_id", how="left", suffixes=("", "_universe"))
    for col in ["symbol", "coin_name", "category"]:
        ucol = f"{col}_universe"
        if ucol in raw.columns:
            raw[col] = raw[ucol].fillna(raw[col])
            raw = raw.drop(columns=[ucol])

    return raw, universe, raw_file


def build_quality_report(raw: pd.DataFrame, universe: pd.DataFrame, expected_days: int = EXPECTED_DAYS) -> pd.DataFrame:
    global_min = raw["date"].min()
    global_max = raw["date"].max()
    report = raw.groupby("coin_id").agg(
        symbol=("symbol", "first"),
        coin_name=("coin_name", "first"),
        category=("category", "first"),
        unique_days=("date", "nunique"),
        min_date=("date", "min"),
        max_date=("date", "max"),
        missing_price=("price_usd", lambda s: int(s.isna().sum())),
        zero_or_negative_price=("price_usd", lambda s: int((s <= 0).sum())),
        median_volume_usd=("volume_usd", "median"),
        median_market_cap_usd=("market_cap_usd", "median"),
    ).reset_index()

    report["expected_days"] = expected_days
    report["coverage_ratio"] = report["unique_days"] / expected_days
    report["passes_coverage"] = report["coverage_ratio"] >= MIN_COVERAGE_RATIO
    report["global_min_date"] = global_min
    report["global_max_date"] = global_max

    # Ensure all universe coins appear, even if raw data failed.
    if "coin_id" in universe.columns:
        report = universe[["coin_id", "symbol", "coin_name", "category"]].drop_duplicates("coin_id").merge(
            report.drop(columns=["symbol", "coin_name", "category"], errors="ignore"),
            on="coin_id", how="left"
        )
        report["unique_days"] = report["unique_days"].fillna(0).astype(int)
        report["expected_days"] = report["expected_days"].fillna(expected_days).astype(int)
        report["coverage_ratio"] = report["unique_days"] / expected_days
        report["passes_coverage"] = report["coverage_ratio"] >= MIN_COVERAGE_RATIO

    reason = []
    for _, r in report.iterrows():
        if r.get("unique_days", 0) == 0:
            reason.append("No valid downloaded rows")
        elif not bool(r.get("passes_coverage", False)):
            reason.append(f"Coverage below threshold ({r.get('unique_days', 0)}/{expected_days} days)")
        elif r.get("zero_or_negative_price", 0) > 0:
            reason.append("Contains zero/negative price rows before cleaning")
        else:
            reason.append("OK")
    report["validation_note"] = reason
    return report.sort_values(["passes_coverage", "coverage_ratio", "coin_id"], ascending=[True, True, True])


# =========================
# 2. PREPROCESSING
# =========================
def make_panels(raw: pd.DataFrame, valid_coin_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame, pd.DataFrame]:
    data = raw[raw["coin_id"].isin(valid_coin_ids)].copy()

    price = data.pivot(index="date", columns="coin_id", values="price_usd").sort_index()
    volume = data.pivot(index="date", columns="coin_id", values="volume_usd").sort_index()
    mcap = data.pivot(index="date", columns="coin_id", values="market_cap_usd").sort_index()
    tvl = None
    if "tvl_usd" in data.columns:
        tvl = data.pivot(index="date", columns="coin_id", values="tvl_usd").sort_index()

    # Keep dates where all valid coins have price. For valid coins this should preserve the full 365-day window.
    common_dates = price.dropna(how="any").index
    price = price.loc[common_dates]
    volume = volume.loc[common_dates].ffill().bfill()
    mcap = mcap.loc[common_dates].ffill().bfill()
    if tvl is not None:
        tvl = tvl.reindex(common_dates).ffill().bfill()

    returns = np.log(price / price.shift(1)).dropna(how="any")
    z_returns = (returns - returns.mean(axis=0)) / returns.std(axis=0, ddof=0)
    z_returns = z_returns.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="any")

    # Keep panels synchronized with final z-return columns.
    final_cols = list(z_returns.columns)
    price = price[final_cols]
    volume = volume[final_cols]
    mcap = mcap[final_cols]
    returns = returns[final_cols]
    if tvl is not None:
        tvl = tvl[[c for c in final_cols if c in tvl.columns]]

    return price, volume, mcap, tvl, returns, z_returns


def build_tvl_summary(raw: pd.DataFrame, valid_coin_ids: list[str], universe: pd.DataFrame) -> pd.DataFrame:
    """Summarize actual DefiLlama TVL coverage for DeFi coins.

    This table is important for paper alignment: it proves that TVL was attached
    for DeFi coins, while DTW clustering still uses price returns.
    """
    defi_universe = universe[universe.get("category", pd.Series(dtype=str)).astype(str).str.lower().eq("defi")].copy()
    if defi_universe.empty:
        # fallback: infer DeFi from raw category
        defi_universe = raw[raw.get("category", pd.Series(dtype=str)).astype(str).str.lower().eq("defi")][["coin_id", "symbol", "coin_name", "category"]].drop_duplicates("coin_id")
    if defi_universe.empty:
        return pd.DataFrame(columns=["coin_id", "symbol", "coin_name", "category", "has_tvl_column", "tvl_days", "latest_tvl_usd", "median_tvl_usd", "tvl_validation_note"])

    has_tvl = "tvl_usd" in raw.columns
    rows = []
    for _, meta in defi_universe.iterrows():
        coin = meta["coin_id"]
        part = raw[raw["coin_id"].eq(coin)].copy()
        tvl_days = int(part["tvl_usd"].notna().sum()) if has_tvl else 0
        valid_tvl = part.dropna(subset=["tvl_usd"]).sort_values("date") if has_tvl else pd.DataFrame()
        scope = (valid_tvl["tvl_value_scope"].dropna().iloc[-1] if len(valid_tvl) and "tvl_value_scope" in valid_tvl.columns and valid_tvl["tvl_value_scope"].notna().any() else np.nan)
        if tvl_days > 0 and isinstance(scope, str) and "snapshot" in scope:
            note = "OK - actual DefiLlama latest TVL snapshot repeated only for daily row alignment; DTW does not use TVL"
        elif tvl_days > 0:
            note = "OK"
        else:
            note = "TVL not attached yet; run DefiLlama merge package"
        rows.append({
            "coin_id": coin,
            "symbol": meta.get("symbol", coin),
            "coin_name": meta.get("coin_name", coin),
            "category": meta.get("category", "DeFi"),
            "included_in_model": bool(coin in valid_coin_ids),
            "has_tvl_column": bool(has_tvl),
            "tvl_days": tvl_days,
            "tvl_min_date": valid_tvl["date"].min() if len(valid_tvl) else pd.NaT,
            "tvl_max_date": valid_tvl["date"].max() if len(valid_tvl) else pd.NaT,
            "latest_tvl_usd": float(valid_tvl["tvl_usd"].iloc[-1]) if len(valid_tvl) else np.nan,
            "median_tvl_usd": float(valid_tvl["tvl_usd"].median()) if len(valid_tvl) else np.nan,
            "defillama_slug": valid_tvl["defillama_slug"].dropna().iloc[-1] if len(valid_tvl) and "defillama_slug" in valid_tvl.columns and valid_tvl["defillama_slug"].notna().any() else np.nan,
            "tvl_source_url": valid_tvl["tvl_source_url"].dropna().iloc[-1] if len(valid_tvl) and "tvl_source_url" in valid_tvl.columns and valid_tvl["tvl_source_url"].notna().any() else np.nan,
            "tvl_value_scope": scope,
            "tvl_validation_note": note,
        })
    return pd.DataFrame(rows)


# =========================
# 3. DISTANCE MATRICES
# =========================
@njit(cache=True)
def _dtw_distance_numba(x: np.ndarray, y: np.ndarray, radius: int) -> float:
    n = x.shape[0]
    m = y.shape[0]
    if radius < abs(n - m):
        radius = abs(n - m)
    inf = 1e300
    prev = np.empty(m + 1, dtype=np.float64)
    curr = np.empty(m + 1, dtype=np.float64)
    for j in range(m + 1):
        prev[j] = inf
        curr[j] = inf
    prev[0] = 0.0

    for i in range(1, n + 1):
        for j in range(m + 1):
            curr[j] = inf
        j_start = 1
        if i - radius > j_start:
            j_start = i - radius
        j_end = m
        if i + radius < j_end:
            j_end = i + radius
        xi = x[i - 1]
        for j in range(j_start, j_end + 1):
            diff = xi - y[j - 1]
            cost = diff * diff
            a = prev[j]
            b = curr[j - 1]
            c = prev[j - 1]
            mn = a if a < b else b
            mn = mn if mn < c else c
            curr[j] = cost + mn
        tmp = prev
        prev = curr
        curr = tmp
    return math.sqrt(prev[m])


@njit(cache=True)
def _compute_dtw_matrix_numba(series: np.ndarray, radius: int) -> np.ndarray:
    n = series.shape[0]
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = _dtw_distance_numba(series[i], series[j], radius)
            D[i, j] = d
            D[j, i] = d
    return D


def dtw_distance_sakoe_chiba(x: np.ndarray, y: np.ndarray, radius: int) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(_dtw_distance_numba(x, y, int(radius)))


def compute_dtw_matrix(series: np.ndarray, radius: int) -> np.ndarray:
    series = np.asarray(series, dtype=np.float64)
    return np.asarray(_compute_dtw_matrix_numba(series, int(radius)))


def compute_distance_matrices(z_returns: pd.DataFrame) -> dict[str, np.ndarray]:
    series = z_returns.T.to_numpy(dtype=float)
    T = series.shape[1]
    band = max(2, int(SAKOE_CHIBA_RATIO * T))

    D_dtw = compute_dtw_matrix(series, radius=band)
    D_euclidean = squareform(pdist(series, metric="euclidean"))
    corr = np.corrcoef(series)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    D_pearson = 1.0 - corr
    np.fill_diagonal(D_pearson, 0.0)

    return {"DTW": D_dtw, "Euclidean": D_euclidean, "Pearson_1_minus_r": D_pearson}


# =========================
# 4. CLUSTERING + EVALUATION
# =========================
def cluster_from_distance(D: np.ndarray, k: int) -> np.ndarray:
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=k, criterion="maxclust")
    return labels.astype(int)


def evaluate_metric(D: np.ndarray, X_features: np.ndarray, metric_name: str, k_range=K_RANGE) -> tuple[pd.DataFrame, np.ndarray, int]:
    rows = []
    best_score = -np.inf
    best_labels = None
    best_k = None

    n = D.shape[0]
    for k in k_range:
        if k >= n:
            continue
        labels = cluster_from_distance(D, k)
        # Sometimes fcluster may return fewer labels under ties; still valid but check silhouette constraints.
        n_labels = len(np.unique(labels))
        if n_labels < 2 or n_labels >= n:
            sil = np.nan
            db = np.nan
        else:
            sil = silhouette_score(D, labels, metric="precomputed")
            # Davies-Bouldin uses the feature matrix. Labels come from each distance metric.
            db = davies_bouldin_score(X_features, labels)
        rows.append({
            "metric": metric_name,
            "k": int(k),
            "actual_cluster_count": int(n_labels),
            "silhouette_score": float(sil) if pd.notna(sil) else np.nan,
            "davies_bouldin_score": float(db) if pd.notna(db) else np.nan,
        })
        if pd.notna(sil) and sil > best_score:
            best_score = sil
            best_labels = labels
            best_k = int(k)

    return pd.DataFrame(rows), best_labels, best_k


def run_baseline_comparison(z_returns: pd.DataFrame, matrices: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, int]]:
    X = z_returns.T.to_numpy(dtype=float)
    all_eval = []
    best_labels_by_metric = {}
    best_k_by_metric = {}

    for metric, D in matrices.items():
        eval_df, labels, best_k = evaluate_metric(D, X, metric)
        all_eval.append(eval_df)
        best_labels_by_metric[metric] = labels
        best_k_by_metric[metric] = best_k

    baseline = pd.concat(all_eval, ignore_index=True)
    best_rows = baseline.sort_values(["metric", "silhouette_score"], ascending=[True, False]).groupby("metric").head(1)
    return baseline, best_rows.reset_index(drop=True), best_labels_by_metric, best_k_by_metric


# =========================
# 5. MULTI-HORIZON ARI
# =========================
def distance_for_metric(series: np.ndarray, metric: str) -> np.ndarray:
    if metric == "DTW":
        band = max(2, int(SAKOE_CHIBA_RATIO * series.shape[1]))
        return compute_dtw_matrix(series, radius=band)
    if metric == "Euclidean":
        return squareform(pdist(series, metric="euclidean"))
    if metric == "Pearson_1_minus_r":
        corr = np.corrcoef(series)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        D = 1.0 - corr
        np.fill_diagonal(D, 0.0)
        return D
    raise ValueError(metric)


def run_multi_horizon(z_returns: pd.DataFrame, best_k_by_metric: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    horizon_labels = []
    labels_lookup = {}
    n_time = len(z_returns)

    for metric, k in best_k_by_metric.items():
        for h in HORIZONS:
            actual_h = min(h, n_time)
            Zwin = z_returns.tail(actual_h)
            series = Zwin.T.to_numpy(dtype=float)
            D = distance_for_metric(series, metric)
            labels = cluster_from_distance(D, k)
            labels_lookup[(metric, h)] = labels
            for coin, lab in zip(z_returns.columns, labels):
                horizon_labels.append({"metric": metric, "horizon_days": h, "coin_id": coin, "cluster": int(lab)})

    ari_rows = []
    for metric in best_k_by_metric.keys():
        for i, h1 in enumerate(HORIZONS):
            for h2 in HORIZONS[i + 1:]:
                ari = adjusted_rand_score(labels_lookup[(metric, h1)], labels_lookup[(metric, h2)])
                ari_rows.append({"metric": metric, "horizon_a": h1, "horizon_b": h2, "adjusted_rand_index": float(ari)})

    # Per-coin DTW stability: share of horizon pairs where the coin stays in same cluster.
    stability_rows = []
    dtw_labels = {h: labels_lookup[("DTW", h)] for h in HORIZONS if ("DTW", h) in labels_lookup}
    for idx, coin in enumerate(z_returns.columns):
        same = 0
        total = 0
        for i, h1 in enumerate(HORIZONS):
            for h2 in HORIZONS[i + 1:]:
                if h1 in dtw_labels and h2 in dtw_labels:
                    total += 1
                    same += int(dtw_labels[h1][idx] == dtw_labels[h2][idx])
        stability_rows.append({"coin_id": coin, "dtw_horizon_stability": same / total if total else np.nan})

    return pd.DataFrame(ari_rows), pd.DataFrame(horizon_labels), pd.DataFrame(stability_rows)


# =========================
# 6. DTW-NEAREST NEIGHBOR FORECAST
# =========================
def dtw_nn_forecast_one_coin(raw_returns: pd.Series, z_returns: pd.Series, query_days=DTW_NN_QUERY_DAYS, forecast_days=DTW_NN_FORECAST_DAYS, k=DTW_NN_K) -> dict:
    raw_returns = raw_returns.dropna()
    z_returns = z_returns.dropna()
    common_idx = raw_returns.index.intersection(z_returns.index)
    raw = raw_returns.loc[common_idx].to_numpy(dtype=float)
    z = z_returns.loc[common_idx].to_numpy(dtype=float)

    T = len(z)
    if T < query_days * 3 + forecast_days:
        return {"forecast_available": False, "reason": "not_enough_history"}

    query_start = T - query_days
    query = z[query_start:T]
    candidates = []
    # Non-overlapping windows before the query, each with future_days available.
    for start in range(0, query_start - forecast_days - query_days + 1, query_days):
        end = start + query_days
        fut_end = end + forecast_days
        if fut_end <= query_start:
            dist = dtw_distance_sakoe_chiba(query, z[start:end], radius=max(2, int(SAKOE_CHIBA_RATIO * query_days)))
            future_cum = float(np.sum(raw[end:fut_end]))
            candidates.append((dist, start, end, future_cum))

    if len(candidates) < k:
        return {"forecast_available": False, "reason": f"only_{len(candidates)}_candidate_windows"}

    nearest = sorted(candidates, key=lambda x: x[0])[:k]
    future_paths = np.array([x[3] for x in nearest], dtype=float)
    mean_log = float(np.mean(future_paths))
    lo = float(np.percentile(future_paths, 10))
    hi = float(np.percentile(future_paths, 90))

    return {
        "forecast_available": True,
        "mean_7d_log_return": mean_log,
        "mean_7d_return_pct": float((np.exp(mean_log) - 1.0) * 100),
        "ci80_low_log_return": lo,
        "ci80_high_log_return": hi,
        "direction": "UP" if mean_log >= 0 else "DOWN",
        "nearest_window_count": int(k),
        "nearest_avg_distance": float(np.mean([x[0] for x in nearest])),
    }


def rolling_directional_accuracy(raw_returns: pd.Series, z_returns: pd.Series, trials=BACKTEST_TRIALS) -> tuple[float, int]:
    raw_returns = raw_returns.dropna()
    z_returns = z_returns.dropna()
    common_idx = raw_returns.index.intersection(z_returns.index)
    raw = raw_returns.loc[common_idx].to_numpy(dtype=float)
    z = z_returns.loc[common_idx].to_numpy(dtype=float)
    T = len(z)

    min_query_end = DTW_NN_QUERY_DAYS * 2 + DTW_NN_FORECAST_DAYS
    max_query_end = T - DTW_NN_FORECAST_DAYS
    possible_ends = list(range(min_query_end, max_query_end))
    if not possible_ends:
        return np.nan, 0
    test_ends = possible_ends[-trials:]

    correct = 0
    used = 0
    for q_end in test_ends:
        q_start = q_end - DTW_NN_QUERY_DAYS
        query = z[q_start:q_end]
        candidates = []
        for start in range(0, q_start - DTW_NN_FORECAST_DAYS - DTW_NN_QUERY_DAYS + 1, DTW_NN_QUERY_DAYS):
            end = start + DTW_NN_QUERY_DAYS
            fut_end = end + DTW_NN_FORECAST_DAYS
            if fut_end <= q_start:
                dist = dtw_distance_sakoe_chiba(query, z[start:end], radius=max(2, int(SAKOE_CHIBA_RATIO * DTW_NN_QUERY_DAYS)))
                candidates.append((dist, float(np.sum(raw[end:fut_end]))))
        if len(candidates) < DTW_NN_K:
            continue
        nearest = sorted(candidates, key=lambda x: x[0])[:DTW_NN_K]
        pred = float(np.mean([x[1] for x in nearest]))
        actual = float(np.sum(raw[q_end:q_end + DTW_NN_FORECAST_DAYS]))
        correct += int(np.sign(pred) == np.sign(actual) or (pred == 0 and actual == 0))
        used += 1

    return (correct / used if used else np.nan), used


def run_forecasts(returns: pd.DataFrame, z_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for coin in z_returns.columns:
        forecast = dtw_nn_forecast_one_coin(returns[coin], z_returns[coin])
        acc, used = rolling_directional_accuracy(returns[coin], z_returns[coin])
        rows.append({
            "coin_id": coin,
            **forecast,
            "rolling_directional_accuracy": float(acc) if pd.notna(acc) else np.nan,
            "backtest_trials_used": int(used),
        })
    return pd.DataFrame(rows)


# =========================
# 7. COMPOSITE SCORE
# =========================
def minmax(s: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Robust min-max normalization for score components.

    Missing values are replaced with the component median. This is important for
    actual crypto data because some CoinGecko series can return zero or missing
    market-cap values for migrated/legacy assets while still having valid price
    and volume data. The function avoids silently creating NaN final scores.
    """
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().any():
        s = s.fillna(s.median())
    mn, mx = s.min(), s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        out = pd.Series(0.5, index=s.index)
    else:
        out = (s - mn) / (mx - mn)
    return out if higher_is_better else 1.0 - out


def max_drawdown(price: pd.Series) -> float:
    peak = price.cummax()
    dd = (price / peak) - 1.0
    return float(dd.min())


def build_composite_score(price: pd.DataFrame, volume: pd.DataFrame, mcap: pd.DataFrame, tvl: pd.DataFrame | None, returns: pd.DataFrame, stability: pd.DataFrame, dtw_labels: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    btc_col = "bitcoin" if "bitcoin" in returns.columns else returns.columns[0]
    btc_ret = returns[btc_col]
    rows = []

    # Full-horizon DTW cluster labels
    full_cluster = dtw_labels[(dtw_labels["metric"] == "DTW") & (dtw_labels["horizon_days"] == 365)][["coin_id", "cluster"]].rename(columns={"cluster": "dtw_cluster"})

    for coin in returns.columns:
        r = returns[coin].dropna()
        p = price[coin].dropna()
        v = volume[coin].replace(0, np.nan).dropna()
        mc = mcap[coin].replace(0, np.nan).dropna()

        ann_return = float(r.mean() * 365)
        ann_vol = float(r.std(ddof=0) * np.sqrt(365))
        sharpe = float((ann_return - RISK_FREE_RATE) / ann_vol) if ann_vol > 0 else np.nan
        dd = max_drawdown(p)
        current_recovery = float(p.iloc[-1] / p.cummax().iloc[-1]) if p.cummax().iloc[-1] > 0 else np.nan
        volume_burst = float((np.log(v).diff().dropna().abs()).quantile(0.95)) if len(v) > 5 else np.nan
        beta = float(np.cov(r.align(btc_ret, join="inner")[0], r.align(btc_ret, join="inner")[1])[0, 1] / np.var(r.align(btc_ret, join="inner")[1])) if coin != btc_col and np.var(btc_ret) > 0 else 1.0
        tv = pd.Series(dtype=float)
        if tvl is not None and coin in tvl.columns:
            tv = tvl[coin].replace(0, np.nan).dropna()

        # Liquidity proxy follows the paper's idea of using liquidity quality.
        # For DeFi coins, actual DefiLlama TVL is included when available.
        # For non-DeFi coins, or DeFi coins without TVL, the model falls back to CoinGecko volume and market cap.
        if len(v) and len(mc) and len(tv):
            liquidity_raw = float(np.log1p(v.median()) * 0.50 + np.log1p(mc.median()) * 0.25 + np.log1p(tv.median()) * 0.25)
            liquidity_source = "volume_plus_market_cap_plus_defillama_tvl"
        elif len(v) and len(mc):
            liquidity_raw = float(np.log1p(v.median()) * 0.7 + np.log1p(mc.median()) * 0.3)
            liquidity_source = "volume_plus_market_cap"
        elif len(v) and len(tv):
            liquidity_raw = float(np.log1p(v.median()) * 0.65 + np.log1p(tv.median()) * 0.35)
            liquidity_source = "volume_plus_defillama_tvl"
        elif len(v):
            liquidity_raw = float(np.log1p(v.median()))
            liquidity_source = "volume_only_market_cap_unavailable"
        elif len(mc):
            liquidity_raw = float(np.log1p(mc.median()))
            liquidity_source = "market_cap_only_volume_unavailable"
        elif len(tv):
            liquidity_raw = float(np.log1p(tv.median()))
            liquidity_source = "defillama_tvl_only"
        else:
            liquidity_raw = np.nan
            liquidity_source = "unavailable"

        meta = universe[universe["coin_id"] == coin].head(1)
        rows.append({
            "coin_id": coin,
            "symbol": meta["symbol"].iloc[0] if not meta.empty and "symbol" in meta else coin,
            "coin_name": meta["coin_name"].iloc[0] if not meta.empty and "coin_name" in meta else coin,
            "category": meta["category"].iloc[0] if not meta.empty and "category" in meta else "Unknown",
            "annualized_log_return": ann_return,
            "annualized_volatility": ann_vol,
            "max_drawdown": dd,
            "sharpe_ratio": sharpe,
            "beta_vs_btc": beta,
            "current_recovery_ratio": current_recovery,
            "volume_burst": volume_burst,
            "liquidity_raw": liquidity_raw,
            "liquidity_source": liquidity_source,
            "median_tvl_usd": float(tv.median()) if len(tv) else np.nan,
            "tvl_observation_count": int(len(tv)),
        })

    score = pd.DataFrame(rows)
    score = score.merge(stability, on="coin_id", how="left").merge(full_cluster, on="coin_id", how="left")

    risk_vol = minmax(score["annualized_volatility"], higher_is_better=True)
    risk_dd = minmax(score["max_drawdown"].abs(), higher_is_better=True)
    risk_burst = minmax(score["volume_burst"], higher_is_better=True)
    score["risk_component"] = 0.40 * risk_vol + 0.40 * risk_dd + 0.20 * risk_burst
    score["risk_component"] = score["risk_component"].clip(0, 1)

    score["sharpe_norm"] = minmax(score["sharpe_ratio"], higher_is_better=True)
    score["recovery_norm"] = minmax(score["current_recovery_ratio"], higher_is_better=True)
    score["liquidity_norm"] = minmax(score["liquidity_raw"], higher_is_better=True)
    score["dtw_horizon_stability"] = score["dtw_horizon_stability"].fillna(score["dtw_horizon_stability"].median())

    score["composite_score"] = (
        0.30 * (1.0 - score["risk_component"]) +
        0.25 * score["sharpe_norm"] +
        0.20 * score["dtw_horizon_stability"] +
        0.15 * score["recovery_norm"] +
        0.10 * score["liquidity_norm"]
    )
    score = score.sort_values("composite_score", ascending=False).reset_index(drop=True)
    score["rank"] = np.arange(1, len(score) + 1)
    return score


# =========================
# 8. SIMPLE AI AGENT LAYER (DETERMINISTIC FALLBACK)
# =========================
def build_agent_profiles(composite: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    f = forecast[["coin_id", "direction", "mean_7d_return_pct", "rolling_directional_accuracy", "forecast_available"]].copy()
    df = composite.merge(f, on="coin_id", how="left")

    profiles = []
    for _, r in df.iterrows():
        risk_text = "lower-risk relative to this sample" if r["risk_component"] < df["risk_component"].median() else "higher-risk relative to this sample"
        stability_text = "stable across horizons" if r["dtw_horizon_stability"] >= 0.5 else "regime-sensitive across horizons"
        forecast_text = "forecast unavailable" if not bool(r.get("forecast_available", False)) else f"DTW-NN analog direction: {r.get('direction')} ({r.get('mean_7d_return_pct', np.nan):.2f}% mean 7-day return)"
        profiles.append({
            "coin_id": r["coin_id"],
            "symbol": r["symbol"],
            "profile_text": (
                f"{r['symbol']} is ranked #{int(r['rank'])} by the composite score. "
                f"It is classified as {risk_text}, has a DTW cluster label of {int(r['dtw_cluster']) if pd.notna(r['dtw_cluster']) else 'N/A'}, "
                f"and appears {stability_text}. {forecast_text}. "
                f"This profile is an interpretation of the quantitative pipeline, not an autonomous investment recommendation."
            )
        })
    return pd.DataFrame(profiles)


# =========================
# 9. EXPORT
# =========================
def export_outputs(outputs: dict[str, pd.DataFrame], run_summary: dict):
    for name, df in outputs.items():
        df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, default=str, allow_nan=False)

    def _clean_json_value(x):
        if isinstance(x, dict):
            return {k: _clean_json_value(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_clean_json_value(v) for v in x]
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return x
    summary_payload = {
        "run_summary": run_summary,
        "tables": {k: v.replace([np.inf, -np.inf], np.nan).where(pd.notna(v), None).to_dict("records") for k, v in outputs.items() if k in ["baseline_best", "multi_horizon_ari", "composite_score", "dtw_nn_forecast"]}
    }
    with open(OUTPUT_DIR / "analysis_output.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json_value(summary_payload), f, indent=2, default=str, allow_nan=False)

    # Optional Excel export. If engine is missing, CSV outputs are already enough.
    try:
        with pd.ExcelWriter(OUTPUT_DIR / "analysis_output.xlsx") as writer:
            for name, df in outputs.items():
                sheet_name = name[:31]
                df.to_excel(writer, sheet_name=sheet_name, index=False)
    except Exception as e:
        print("Excel export skipped:", e)


# =========================
# 10. MAIN
# =========================
def main():
    print("Loading actual CoinGecko/DefiLlama dataset...")
    raw, universe, input_raw_file = load_actual_dataset()
    quality = build_quality_report(raw, universe)
    quality.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)

    valid_coin_ids = quality.loc[quality["passes_coverage"], "coin_id"].tolist()
    excluded = quality.loc[~quality["passes_coverage"], ["coin_id", "symbol", "unique_days", "coverage_ratio", "validation_note"]]

    if len(valid_coin_ids) < 2:
        raise ValueError("Not enough valid coins after quality filtering.")

    print(f"Universe coins: {len(universe)}")
    print(f"Valid modeling coins: {len(valid_coin_ids)}")
    if not excluded.empty:
        print("Excluded coins due to data quality:")
        print(excluded.to_string(index=False))

    print("Preprocessing: date alignment, log-return, z-normalization...")
    price, volume, mcap, tvl, returns, z_returns = make_panels(raw, valid_coin_ids)
    tvl_summary = build_tvl_summary(raw, valid_coin_ids, universe)

    processed_long = z_returns.reset_index().melt(id_vars="date", var_name="coin_id", value_name="z_log_return")
    returns_long = returns.reset_index().melt(id_vars="date", var_name="coin_id", value_name="log_return")
    processed_long = processed_long.merge(returns_long, on=["date", "coin_id"], how="left")

    print("Computing DTW, Euclidean, and Pearson distance matrices...")
    matrices = compute_distance_matrices(z_returns)
    matrix_tables = []
    for metric, D in matrices.items():
        dfD = pd.DataFrame(D, index=z_returns.columns, columns=z_returns.columns)
        dfD.to_csv(OUTPUT_DIR / f"distance_matrix_{metric}.csv")
        matrix_tables.append({"metric": metric, "shape": str(D.shape), "min_distance": float(np.nanmin(D)), "max_distance": float(np.nanmax(D))})

    print("Running hierarchical clustering + baseline comparison...")
    baseline_all, baseline_best, labels_by_metric, best_k_by_metric = run_baseline_comparison(z_returns, matrices)

    cluster_rows = []
    for metric, labs in labels_by_metric.items():
        for coin, lab in zip(z_returns.columns, labs):
            cluster_rows.append({"metric": metric, "coin_id": coin, "cluster": int(lab), "best_k": int(best_k_by_metric[metric])})
    cluster_assignments = pd.DataFrame(cluster_rows)

    print("Running multi-horizon ARI...")
    multi_horizon_ari, horizon_clusters, stability = run_multi_horizon(z_returns, best_k_by_metric)

    print("Running DTW-NN forecast and rolling backtest...")
    forecast = run_forecasts(returns, z_returns)

    print("Building composite score...")
    composite = build_composite_score(price, volume, mcap, tvl, returns, stability, horizon_clusters, universe)

    print("Building deterministic AI-agent profiles...")
    agent_profiles = build_agent_profiles(composite, forecast)

    run_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_raw_file": str(input_raw_file),
        "paper_alignment": {
            "actual_data_source": str(input_raw_file),
            "defillama_tvl_integration": "Detected and used as DeFi supporting liquidity variable" if "tvl_usd" in raw.columns else "Not detected; run DefiLlama TVL merge package",
            "intended_sample_size_from_paper": 50,
            "valid_modeling_coin_count": len(valid_coin_ids),
            "excluded_coin_count": int((~quality["passes_coverage"]).sum()),
            "horizons": HORIZONS,
            "distance_metrics": list(matrices.keys()),
            "dtw_sakoe_chiba_ratio": SAKOE_CHIBA_RATIO,
            "forecast_query_days": DTW_NN_QUERY_DAYS,
            "forecast_neighbor_k": DTW_NN_K,
            "composite_weights": {"one_minus_risk": 0.30, "sharpe": 0.25, "stability": 0.20, "recovery": 0.15, "liquidity": 0.10},
        },
        "date_range": {"price_start": str(price.index.min().date()), "price_end": str(price.index.max().date()), "return_observations": int(len(returns))},
        "excluded_coins": excluded.to_dict("records"),
        "best_k_by_metric": {k: int(v) for k, v in best_k_by_metric.items()},
        "best_baseline_rows": baseline_best.to_dict("records"),
    }

    outputs = {
        "data_quality_report": quality,
        "defillama_tvl_summary": tvl_summary,
        "processed_log_returns": processed_long,
        "baseline_all_k": baseline_all,
        "baseline_best": baseline_best,
        "cluster_assignments": cluster_assignments,
        "multi_horizon_ari": multi_horizon_ari,
        "horizon_cluster_assignments": horizon_clusters,
        "coin_stability": stability,
        "dtw_nn_forecast": forecast,
        "composite_score": composite,
        "agent_profiles": agent_profiles,
        "distance_matrix_summary": pd.DataFrame(matrix_tables),
    }
    export_outputs(outputs, run_summary)
    print("Done. Outputs saved to:", OUTPUT_DIR.resolve())
    print("Top 5 composite score:")
    print(composite[["rank", "symbol", "coin_id", "category", "composite_score"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
