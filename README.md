# Causal-Chain-Inspired Model for Interpretable Credit Decision-Support: Stage-by-Stage Decision Records and the Structural Audit Pipeline (SAP)

Reference implementation of **CCD-ISI**, an intrinsically structured neural architecture for tabular credit-risk assessment, together with the nine public credit datasets it expects.

The model couples (i) a sequential gate-chain that propagates signals along a feature ordering, (ii) a parallel skip-MLP branch that preserves fitting capacity, and (iii) a Causal-Chain Information Bottleneck (CCIB) regularizer that penalizes gate-target covariance while retaining gate variance. The ordering is learned during training through a Gumbel-Sinkhorn permutation layer and frozen at inference from skip-MLP weight norms (the `skiporder` scheme). Predictive and calibration metrics are produced in a single run.

---

## Repository contents

| Path | Description |
|---|---|
| `CCD-ISI3.0.py` | The complete experiment script. Self-contained: no local module imports and no hard-coded absolute paths. |
| `data/Jdatasets/` | Not distributed here. Place the nine CSV files described below in this folder, or point `--data_dir` at the folder containing them. |

`CCD-ISI3.0.py` depends only on `numpy`, `pandas`, `torch`, and `scikit-learn`.

---

## Requirements

Tested with:

| Package | Version |
|---|---|
| Python | 3.9.12 |
| numpy | 1.26.4 |
| pandas | 1.5.3 |
| scikit-learn | 1.6.1 |
| torch | 2.8.0 (CPU build) |

A CUDA build is used automatically if available; the reference numbers were produced on CPU.

---

## Data

Nine public credit datasets are used. The manuscript's Datasets section gives the source and preprocessing of each; this repository does not redistribute them. Each dataset must be supplied as one CSV file in which the feature columns come first and the binary label is the last column. Feature columns must already be numerically encoded, because the script reads them with `DataFrame.values.astype(float32)` and performs no categorical encoding.

| Dataset | Expected file name | Instances n | Features d | Positive rate |
|---|---|---|---|---|
| SouthGermanCredit | `SouthGermanCredit.csv` | 1,000 | 20 | 0.3000 |
| GiveMeSomeCredit | `give me some credit.csv` | 150,000 | 10 | 0.0668 |
| HomeEquityLoan | `HomeEquityLoan.csv` | 5,960 | 16 | 0.1995 |
| Polish_Bankruptcy5 | `polish_Bankruptcy5.csv` | 5,910 | 64 | 0.0694 |
| pcl | `pcl China Credit.csv` | 10,000 | 36 | 0.1683 |
| TaiwanBank | `taiwan_bankruptcy.csv` | 6,819 | 95 | 0.0323 |
| TaiwanCredit | `taiwan_credit.csv` | 30,000 | 23 | 0.2212 |
| bank-full | `bank-full.csv` | 45,211 | 16 | 0.1170 |
| CreditRisk | `credit_risk_dataset.csv` | 32,581 | 11 | 0.2182 |

The two unique label values are mapped to 0 and 1 in ascending order, so the positive rate above is the fraction of the larger label value. If a dataset stores the label elsewhere, pass `--label-col` with the column index or name.

Data directory resolution: `--data_dir` if given; otherwise the script probes, relative to its own location, `./data/Jdatasets`, `./data`, `./Jdatasets`, `./keel_raw/Jdatasets`, and `./`, and uses the first one that contains `SouthGermanCredit.csv`.

```
CCD-ISI3.0.py
data/
  Jdatasets/
    SouthGermanCredit.csv
    give me some credit.csv
    HomeEquityLoan.csv
    polish_Bankruptcy5.csv
    pcl China Credit.csv
    taiwan_bankruptcy.csv
    taiwan_credit.csv
    bank-full.csv
    credit_risk_dataset.csv
```

---

## Usage

```bash
# Full protocol: 3 repeats x 5 folds over all nine datasets (the paper's setting)
python CCD-ISI3.0.py

# Quick sanity check: SouthGermanCredit, 1 repeat x 2 folds (about 10 s on CPU)
python CCD-ISI3.0.py --smoke

# A subset of datasets
python CCD-ISI3.0.py --datasets SouthGermanCredit,TaiwanCredit,CreditRisk

# Explicit data and output directories
python CCD-ISI3.0.py --data_dir /path/to/csv_folder --out_dir ./results
```

| Argument | Default | Meaning |
|---|---|---|
| `--smoke` | off | Forces SouthGermanCredit, 1 repeat and 2 folds, and prefixes output files with `smoke_` |
| `--datasets` | all nine | Comma-separated subset of dataset names |
| `--data_dir` | auto-resolved | Folder containing the CSV files |
| `--out_dir` | current directory | Where result CSVs are written |
| `--repeats` | 3 | Outer repeats; repeat r uses seed 42 + 1000*r |
| `--folds` | 5 | Folds per repeat, KFold with shuffle and random_state 42 + 1000*r |
| `--epochs` | 40 | Joint-training epochs |
| `--skip-pre` | 20 | Skip-branch pre-training epochs |
| `--label-col` | last column | Label column index or name |

Fixed hyper-parameters, identical to the values reported in the manuscript:

```
K = 8                     SKIP_HIDDEN = 32          BATCH_SIZE = 64
LR = 5e-4                 ORDER_LR = 5e-3           ORDER_MODE = skiporder
CCIB_BETA = 0.1           CCIB_GAMMA = 0.005        ENTROPY_LAMBDA = 0.002
L_CF_ALPHA = 0.01         DAG_MU = 0.0003           threshold = 0.5
bias_reg_weight = 0.25 * min(pos_weight, 5.0)
```

---

## Outputs

Four CSV files are written, prefixed with `smoke_` in smoke mode and with `ccd_isi_` otherwise:

| File | Content |
|---|---|
| `ccd_isi_table.csv` | Per-dataset mean and standard deviation of AUC, Precision, Recall, F1, Gmean and MCC over all folds |
| `ccd_isi_agg.csv` | Mean of the per-dataset means, i.e. the CCD-ISI row of the main comparison table |
| `ccd_isi_calibration.csv` | Pooled out-of-fold Brier score, ECE and MCE with 10 bins, and logit-calibration slope and intercept |
| `ccd_isi_reliability_curves.csv` | Reliability-curve bins: bin index, bin centre, empirical positive rate, bin count |

Per-fold metrics are also printed to stdout, together with an acyclicity diagnostic of the learned ordering matrix for the first repeat and first fold of each dataset: cycle lengths, forward and backward edge counts, bidirectional edge count, and mean and maximum edge weight.

---

## Protocol and implementation notes

- **Resampling.** Within each fold the outer training part is split 87.5/12.5 into `tr` and `val`, and the final training set is `tr` union `val`; the held-out fold is used only for scoring. This matches the protocol used for all baselines in the manuscript, so per-dataset numbers are directly comparable.
- **No leakage.** `StandardScaler` is fitted on the training part of each fold only and then applied to the held-out fold.
- **Two-stage training.** The skip branch is first trained alone for 20 epochs with the gates and the ordering frozen; gate weights are then initialised from the top-K skip-norm magnitudes and all components are trained jointly for 40 epochs while the Gumbel-Sinkhorn temperature is annealed.
- **Inference ordering.** The permutation layer is discarded at inference; the K gates read the K features ranked by descending L2 norm of the first skip-layer weight column.
- **Metrics.** All predictive metrics use the fixed threshold 0.5. Calibration statistics are computed on all out-of-fold predictions pooled per dataset.
- **Determinism.** Seeds are fixed throughout, so repeated runs with the same library versions and the same hardware reproduce the reported numbers. Different BLAS builds or thread counts may change the last digits.

---

## Citation

If you use this code, please cite the accompanying manuscript; the full reference will be added upon publication.

## License

To be specified by the authors.
