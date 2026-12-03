# Attribution Scale and SHAP Stability Rankings in Fraud Detection

Replication code and aggregate data for the manuscript by Ioana Delia Diaconu and Daniel Traian Pele.

The repository contains the materials used in the current manuscript: the paired IEEE-CIS analysis, the wide Gaussian and CatBoost checks, training on separate periods, successive temporal cutoffs, and fixed-training refits on IEEE-CIS and Elliptic. The public data are aggregate estimates and seed-pair summaries. Download the original transactions from their sources to fit the models again.

## Start here

```sh
cd GNNXAI_ieee_paired
python -m pip install -r requirements.txt
python GNNXAI_ieee_paired.py
python reproduce_tables.py
```

The first command after installation checks the primary Jensen-Shannon contrast from the deposited seed-level results. The second reproduces the numerical tables from aggregate data and compares them with the manuscript table sources. Neither downloads data nor retrains models.

- [Full replication instructions](GNNXAI_ieee_paired/README.md)
- [IEEE-CIS reference results](GNNXAI_ieee_paired/reference/)
- [Elliptic refitting experiment](GNNXAI_ieee_paired/elliptic_refits/)
- [Manuscript table and figure sources](GNNXAI_ieee_paired/submission/source/)

## Experiments and manuscript tables

| Manuscript table | Material |
| --- | --- |
| 2: attribution scales | `wasserstein_by_seed.csv`, `context_by_seed.csv` |
| 3: paired marginal and local comparisons | `paired.csv`, `intervals.csv` |
| 4: shorter feature lists | `shortlists_by_seed.csv` |
| 5: fixed-training refits | `elliptic_refits/reference/seed_pairs.csv`, `elliptic_refits/ieee_reference/graph_pairs.csv` |
| B1: separate-period training | `stage_results.csv`, `stage_blocks.csv`, `stage_intervals.csv` |
| B2: paired AUC contrasts | `context_by_seed.csv`, `stage_block_draws.csv`, `cat_auc_block_draws.csv` |
| B3: successive temporal cutoffs | `rolling_fits.csv`, `rolling_auc_contrasts.csv`, `rolling_updates.csv` |

Tables 1 and 6 describe the experimental design and interpretation of the diagnostics. They contain no additional estimated results. File names in the table are relative to `GNNXAI_ieee_paired/reference/`, except for the explicitly named Elliptic paths.

The scale reversal is evaluated on IEEE-CIS. Elliptic extends the fixed-training refit comparison. At the Elliptic cutoff there are no eligible historical-to-later graph edges; the later transactions receive the learned transformation of their own fields. Intervals over training seeds are conditional on the evaluated transactions; the predictive day-block intervals are conditional on the fitted models.

## Data and environment

The [IEEE-CIS files](https://www.kaggle.com/competitions/ieee-fraud-detection/data) require acceptance of the competition rules. The [Elliptic transaction graph](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) is downloaded separately. Raw transaction files and payment-level predictions are excluded from this repository. Input hashes and run details are provided in the reference manifests. Package versions are in [requirements.txt](GNNXAI_ieee_paired/requirements.txt).

The main branch presents one replication package for the current manuscript. Earlier analyses remain in Git history.
