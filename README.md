# Replication code for *Who Makes Money Trading Football on Polymarket?*

This folder contains the scripts that collect the sample and compute the results in the paper. It does not contain the downloaded files. Those files include every wallet address and are available from the author on request. They should not be added to this repository.

The code reads public Polymarket interfaces. It does not place orders, and it does not need an API key.

Replace the copyright line in `LICENSE` with your name before you publish the repository. The MIT licence covers this code. It does not cover the trade files.

## What a run produces

Running the scripts writes into `data/` and `output/`. Both are listed in `.gitignore` because the outputs contain wallet addresses. `output/pilot_validation.json`, written by the World Cup downloader, is one of those files.

## Order

From this directory:

1. `src/population_catalog.py` reads the market catalogue.
2. `src/download_wc.py` downloads the World Cup moneyline trades.
3. `src/population_fills.py` builds the manifest. The corrected tape is `src/population_fills_v2.py`, which keeps repeated fills and does not modify the first download. `src/run_corrected_rebuild.py` restarts that download and then builds the tables. A full population download is an afternoon at 3 requests per second.
4. `src/population_settle.py` reads settlement values.
5. `src/wc_deep_fills.py` and `src/wc_score_states.py` add the deeper World Cup book used for the portfolio section. `src/wc_score_validate.py` checks that book.
6. `src/population_build_v2.py` builds the wallet tables in `output/tables_v2`.
7. `src/phase2a_features.py` builds the cohort membership.
8. `src/v2/a1_panel_and_tiers.py` builds the wallet-by-match panel.
9. `output/paper/persistence_scale/src/k_persistence_scale.py` builds the wallet file used by the later scripts.
10. `output/paper/final_empirical_closeout/src/01_groups.py`, `02_capital.py`, and `03_luck.py` compute the groups, the capital clock, and the no-edge benchmark.
11. `output/paper/final_v8_investigation/src/04_sims.py` runs the 20,000-season benchmarks. `05_peer.py` runs the same-match comparison.
12. `output/paper/final_closeout_v8/src/06_peer_exact.py` runs the same-contract, same-price comparison.
13. `output/paper/final_persistence_skill/src/03_exclude_both.py` repeats the no-edge summary with both named accounts removed.
14. `output/paper/manuscript_v13/src/stable_average.py` is the constant-edge benchmark.
15. `output/paper/jse_v22/checks/check_constant_edge_before_fees.py` is the before-fee version of that benchmark.
16. `output/paper/full_world_cup_portfolios/src/` and `output/paper/portfolio_census_closeout/src/` reconstruct the World Cup positions.
17. The figure scripts are `output/paper/jse_v22/figures.py`, `output/paper/jse_v22/figure_s1.py`, and the `04_figures.py` and `10_figures.py` scripts next to the calculations.

Named accounts are selected by the rules in the paper. P001 is the largest club-period profit among the 28 repeat winners. L001 is the largest season profit among the 191 large accounts. No address is written into these scripts.

## Seeds

| Calculation | Seed | Draws |
| --- | --- | --- |
| No-edge benchmark, with and without P001 | 20261105 | 20,000 |
| Constant-edge benchmark | 20261105 | 20,000 |
| Same-match comparison | 20261105 | 10,000 |
| No-edge summary with both named accounts removed | 20261105 | 2,000 |
| Same contract and price band | 20261106 | 1,000 |
| Constant-edge benchmark before fees | 20261111 | 1,000 |

## Publishing

This folder is not yet a git repository. Review it, then run `git init` here. Do not turn the research project into the public repository. Search the tree for wallet addresses and for `/Users/` before the first commit.
