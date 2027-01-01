# DTW for cryptocurrency movement-pattern clustering

Code and derived results for

> T. Y. Iman and A. P. Kemala, "Effectiveness of Dynamic Time Warping for Cryptocurrency Movement Pattern
> Clustering: A Multi-horizon Comparative Study," in *Proc. 1st International Conference on Computing and Digital
> Technology (ICoDiT 2026)*, 2026 (to appear; the proceedings are planned for Springer's Communications in Computer
> and Information Science series).

The study asks whether Dynamic Time Warping (DTW) is a better distance measure than Euclidean distance and
Pearson(1−r) for clustering the daily return patterns of 50 cryptocurrencies (18 July 2025 – 17 July 2026), and
whether DTW nearest-neighbour (DTW-NN) forecasting has directional skill. The main findings:

- On z-normalised series the squared Euclidean distance equals 2T(1−r) exactly, so the two linear "baselines" are
  one measure.
- The silhouette score cannot rank distance measures: one fixed partition scores 0.332 under Euclidean distance and
  0.523 under Pearson(1−r).
- In a six-way fair test with paired statistical inference, DTW is never significantly better than the linear
  baseline outside its own warped geometry, in any of five non-overlapping yearly windows (2021–2026). Daily crypto
  returns co-move at lag 0, so there is no lag for the warping to align.
- DTW-NN reaches 59.8% directional accuracy, the same as the 59.9% no-information rate of its own test set
  (modified Diebold–Mariano test, p = 0.97).

## Repository layout

```
2_Dataset/            coin list (50 coins, 7 categories); regime/: Binance Vision closes, validation, coins per window
3_Code/               all analysis code
  1_fetch_data.py … 4_crypto_dtw_pipeline.py   data download and the main pipeline
  5_make_paper_figures.py                      figures (thesis version)
  7_build_dashboard_data.py                    data file for the dashboard
  fairtest/            six-way fair test (linkage, band, stablecoins, k-medoids, PAM, external validity)
  revision/            paired statistics, forecasting baselines, composite sensitivity, lag-0 mechanism
  regime/              Binance Vision download and the five yearly windows
4_Results/            derived outputs of the main window (no return series)
6_Robustness_W1/      derived outputs of the robustness check (earlier window; 49 of 50 coins, see below)
5_Figures/            figures of the thesis version of the paper
7_Dashboard/          decision-support dashboard (single HTML file)
10_ICoDiT2026/        table builder (revisi_reviewer/hasil_revisi.py) and the script that draws the conference figures
```

The main analysis uses 50 coins. The robustness check reruns it on an earlier window (13 June 2025 – 12 June 2026), where
MATIC has only 128 of 365 days of data because of its migration to POL and is excluded, so 49 coins remain. The main
window uses the successor token POL and keeps all 50.

The folder names follow the authors' project package, because every script locates its inputs relative to the
folder that contains `2_Dataset/`. The scripts are copied from the version that produced the paper; the only edits are
to file paths: inputs and outputs are resolved inside this repository, and old local fallback paths now read `<local>`.
The figures of the conference paper are not included before it is published; `make_cr_figures.py` redraws them.

## Data

Price and market data: **Data provided by [CoinGecko](https://www.coingecko.com)** (main and robustness windows),
[Binance Vision](https://data.binance.vision) (earlier yearly windows) and [DefiLlama](https://defillama.com) (TVL).
This project is not affiliated with or endorsed by any of them. The scripts download the data directly from these
providers; anyone who runs them is responsible for following each provider's terms of use.

The Binance Vision daily closes behind the four earlier yearly windows **are included** (`2_Dataset/regime/`), under
their CC BY-NC-SA 4.0 licence ([DATA_LICENSE](2_Dataset/regime/DATA_LICENSE.md)), so those windows can be rerun
exactly. The CoinGecko and DefiLlama series of the main and robustness windows are kept by the authors in the frozen form
used for the paper, but they are **not** redistributed, and cannot be shared on request either, because those providers' terms do not allow it; see [2_Dataset/README.md](2_Dataset/README.md)
for how to obtain them yourself. The results needed to rebuild every table are included in `4_Results/` and
`6_Robustness_W1/`. Columns that held provider values (median volume, market capitalisation and TVL in USD,
CoinGecko market-cap ranks, and the raw liquidity value computed from them) were removed from the copies of the result
files in this repository; all other columns are unchanged.

## Requirements

Python 3.11.9 and the package versions used for the paper:

```bash
pip install -r requirements.txt
```

## Reproducing the results

Run from the repository root unless a step says otherwise.

1. **Data** (internet needed): `python 3_Code/1_fetch_data.py`, then `python 3_Code/2_make_pipeline_inputs.py`, then
   `python 3_Code/3_merge_tvl_defillama.py`. This writes `2_Dataset/crypto_cache_v2_pol.json` and
   `2_Dataset/market_data_with_tvl.csv`.
2. **Main pipeline**: the pipeline reads its two CSV files from the working directory and writes
   `analysis_results/` there.
   ```bash
   cd 4_Results
   cp ../2_Dataset/market_data_with_tvl.csv ../2_Dataset/coin_universe.csv .
   python ../3_Code/4_crypto_dtw_pipeline.py
   cd ..
   ```
3. **Fair test**: run each script in `3_Code/fairtest/` (`exp_linkage.py`, `exp_band.py`, `exp_nostable.py`,
   `exp_kmedoids.py`, `exp_pam_restart.py`, `exp_external.py`, `exp_silhouette_scale.py`). Outputs go to
   `4_Results/fairtest_output/` (`exp_linkage.py` writes next to itself). The robustness-window copies are in
   `6_Robustness_W1/fairtest_scripts/`.
4. **Paired statistics and baselines**: `python 3_Code/revision/r1_fairtest_stats.py` (1,000 half-samples;
   `r1_fairtest_stats.py 1000 boot` gives the ordinary bootstrap kept as a sensitivity check), then `r2_forecast_baselines.py`,
   `r3_composite_sensitivity.py`, `r5_mechanism_categories.py`, `r6_band_identity_ksens.py`. Outputs go to
   `4_Results/revision_output/`.
5. **Regime windows**: the Binance Vision closes are included, so the four earlier windows of Table 8 can be recomputed
   from this repository alone: `python 3_Code/regime/2_regime_windows.py 1000 --binance-only` and
   `python 3_Code/revision/r5_mechanism_categories.py --binance-only` (outputs end in `_binance_only`; checked to match
   `r4_regime_summary.csv` and `out_r5_mechanism_categories.txt` exactly). The 2025–26 row, the pooled row and the
   source check also need the CoinGecko data of the main window (steps 1–2); with it, run both scripts without the
   option. To rebuild the Binance data:
   `python 3_Code/regime/1_fetch_binance.py` (downloads the daily closes from data.binance.vision and validates them
   against CoinGecko; needs the CoinGecko cache of the main window) and `python 3_Code/regime/1b_substitutes.py`
   (keeps every earlier window at 50 coins: a coin without a valid Binance series covering the window from its first
   to its last day is replaced by the largest coin of the same category that has one, or of any category when none
   is left; the rule is in the script header and the result in `2_Dataset/regime/window_universe.csv`;
   `--reuse` only re-downloads the closes of the listed substitutes).
6. **Tables and figures**: `python 10_ICoDiT2026/revisi_reviewer/hasil_revisi.py` prints the rows of Tables 4–6 and 8
   straight from `4_Results/revision_output/`; `python 10_ICoDiT2026/camera_ready/make_cr_figures.py` draws the
   figures of the conference paper; `python 3_Code/5_make_paper_figures.py` draws the thesis figures.
7. **Dashboard** (optional): copy `2_Dataset/crypto_cache_v2_pol.json` to `3_Code/crypto_cache.json`, run
   `python 3_Code/7_build_dashboard_data.py`, then open `7_Dashboard/dashboard.html`.

`hasil_revisi.py` in step 6 works on a fresh clone, because the derived outputs are included; the figure scripts need
the return series from steps 1–2. **Exact** reproduction of steps 1–5 for the
main window needs the frozen data cache of 17 July 2026: the free CoinGecko API only serves the most recent 365
days, so a new download covers a different window; on 31 October 2026 it also served late-February to March 2026
prices that differ from the same series downloaded on 17 July 2026 (by up to 41% for Algorand). That cache cannot be
shared under CoinGecko's terms, so a new download reproduces the method on a different window rather than the exact
numbers. Random seeds are fixed in the code.

## Where each result comes from

| Conference paper | Output file | Script |
|---|---|---|
| Table 1 (coin universe) | `2_Dataset/coin_universe.csv` | `3_Code/2_make_pipeline_inputs.py` |
| Table 2, Fig. 2 (validity at best K, validity against K) | `4_Results/analysis_results/baseline_all_k.csv` | `3_Code/4_crypto_dtw_pipeline.py` |
| Table 3 (Euclidean vs Pearson partitions) | `4_Results/fairtest_output/out_linkage.txt` | `3_Code/fairtest/exp_linkage.py` |
| Table 4 (fair test, paired statistics) | `4_Results/revision_output/r1_summary.csv` | `3_Code/revision/r1_fairtest_stats.py` |
| Table 5 (fair test by band) | `r1_bands.csv`, `r6_band_identity.csv` | `r1_fairtest_stats.py`, `r6_band_identity_ksens.py` |
| Table 6, Fig. 4 (DTW-NN vs five baselines) | `r2_forecast_summary_main.csv`, `r2_forecast_summary_robustness.csv` | `3_Code/revision/r2_forecast_baselines.py` |
| Table 7 (composite top and bottom five) | `4_Results/analysis_results/composite_score.csv` | `3_Code/4_crypto_dtw_pipeline.py` |
| Table 8 (five yearly windows) | `4_Results/revision_output/r4_regime_summary.csv` | `3_Code/regime/2_regime_windows.py` |
| Coins in each yearly window | `2_Dataset/regime/window_universe.csv` | `3_Code/regime/1b_substitutes.py` |
| Lag-0 co-movement, category validity | `out_r5_mechanism_categories.txt` | `3_Code/revision/r5_mechanism_categories.py` |
| Composite weight sensitivity | `r3_composite_sensitivity.csv` | `3_Code/revision/r3_composite_sensitivity.py` |
| Sensitivity to k (DTW-NN) | `out_r6_band_identity_ksens.txt` | `3_Code/revision/r6_band_identity_ksens.py` |
| Silhouette scale invariance | `4_Results/fairtest_output/out_silhouette_scale.txt` | `3_Code/fairtest/exp_silhouette_scale.py` |

File names without a folder are in `4_Results/revision_output/`.

## Notes

- `1_fetch_data.py` and `3_merge_tvl_defillama.py` switch off TLS certificate verification (`ssl.CERT_NONE`)
  because an antivirus on the authors' machine intercepted HTTPS. Remove that line on a normal network.
- Some scripts keep absolute fallback paths from the authors' machine; they are used only when the relative path
  does not exist.
- `3_Code/8_nir_paired_ttest.py` is the paired t-test across coins of an earlier draft. It treats coins as
  independent although they move together on the same dates, so the paper uses the date-level Diebold–Mariano test
  in `3_Code/revision/r2_forecast_baselines.py` instead.
- Code comments and log files are partly in Indonesian.

## AI usage

AI assistance was used for parts of the analysis and plotting code, in particular the fair-test, revision and regime
scripts; the tools are named in the AI Usage Declaration of the paper. Every number in the paper was produced by running the code in this repository.
No data or results were generated by AI. T. Y. Iman is responsible for the software, as stated in the paper's Author
Contributions. In the dashboard of this repository, the AI agent runs in its rule-based fallback mode; the notebook that
calls a language model is not included.

## License

The code and the derived result files are released under the MIT License (see [LICENSE](LICENSE)), except the Binance
Vision closes in `2_Dataset/regime/` and the yearly-window results computed from them, which stay under CC BY-NC-SA
4.0 as the Binance Vision Dataset Terms require ([DATA_LICENSE](2_Dataset/regime/DATA_LICENSE.md)). CoinGecko and
DefiLlama data remain subject to their own terms.

## Citation

```bibtex
@inproceedings{iman2026dtw,
  author    = {Iman, Tyrone Yutanesy and Kemala, Ade Putera},
  title     = {Effectiveness of Dynamic Time Warping for Cryptocurrency Movement Pattern Clustering:
               A Multi-horizon Comparative Study},
  booktitle = {Proceedings of the 1st International Conference on Computing and Digital Technology (ICoDiT 2026)},
  year      = {2026},
  note      = {To appear; proceedings planned for Springer CCIS}
}
```
