# Data

Included:

- `coin_universe.csv`: the 50 coins (CoinGecko id, symbol, name) and the seven categories assigned by the authors
  (six by a coin's main function, one by its size). POL replaces MATIC, whose public series ends in October 2025.
- `regime/binance_daily.csv`, `regime/binance_daily_substitutes.csv`: daily closes (in USDT) of the coins' USDT spot
  pairs from [Binance Vision](https://data.binance.vision), June 2021 – September 2026, used for the four earlier yearly
  windows. Dates are shifted by one day so that the close of day d sits on d + 1, matching CoinGecko's 00:00 UTC
  stamps. **Licence: CC BY-NC-SA 4.0** (Binance Vision Dataset Terms); see [regime/DATA_LICENSE.md](regime/DATA_LICENSE.md).
- `regime/binance_validation.csv`: for each paper coin, how closely its Binance series matches the paper's CoinGecko data
  over the 400 days of the main and robustness windows (median price ratio, daily log-return correlation) and whether
  it passed. Rule: ratio within 2% and correlation of at least 0.95, or ratio within 0.5% for stablecoins. USDT, DAI,
  LEO, OKB and CRO have no USDT pair on Binance; the FRAX pair is a different asset; Monero was delisted in 2024.
- `regime/window_universe.csv`: the 50 coins of each earlier yearly window, with their category, role (paper coin,
  substitute of the same category, or fallback substitute from another category when no candidate of the category was
  left) and Binance pair.
- `regime/substitute_validation.csv`: every substitute candidate that was checked, with its Binance pair and the same
  validation statistics, computed on 1 April – 30 September 2026 (the current CoinGecko series for late February to
  March 2026 no longer match the 17 July download; see the main README).
- `regime/cg_pool_snapshot.csv`: the order in which candidates were tried in each category (`pool_rank`, by CoinGecko
  market capitalisation on 31 October 2026; the rank values themselves are not included).

Not included (terms of use of the data providers):

| File | Source | Created by |
|---|---|---|
| `crypto_cache_v2_pol.json` | CoinGecko `market_chart` (price, volume, market capitalisation; 18 Jul 2025 – 17 Jul 2026) | `3_Code/1_fetch_data.py` |
| `market_data_with_tvl.csv` | the cache above plus DefiLlama TVL for the ten DeFi coins | `3_Code/2_make_pipeline_inputs.py`, `3_Code/3_merge_tvl_defillama.py` |

The free CoinGecko API only serves the most recent 365 days, so downloading today gives a different window from the
paper. The frozen cache of 17 July 2026 and the return series derived from it cannot be shared, because CoinGecko's
API terms do not allow the data to be redistributed. Data provided by [CoinGecko](https://www.coingecko.com); TVL
from [DefiLlama](https://defillama.com). Use each provider's data under its own terms.
