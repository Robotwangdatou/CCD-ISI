# CCD‑ISI
Source code for the paper: Causal‑Chain Differentiable Information‑Regularized model for Interpretable credit decision‑support (CCD‑ISI).

This repository contains the PyTorch implementation of CCD‑ISI, including end‑to‑end training pipeline, evaluation metrics, counterfactual response analysis, and interpretability artifact extraction for credit‑risk modeling.

> The code reproduces the 10‑repeats × 5‑fold cross‑validation experiments reported in Section 4 of the manuscript.

## Environment Requirements
Python >= 3.9

## Project Structure
```
CCD‑ISI/
├── main.py               # Main batch‑run training & evaluation script
├── requirements.txt      # Python dependency list
├── Jdatasets/            # Place preprocessed CSV datasets here
├── outputs/              # Generated metrics CSV files
└── interpretability_outputs/  # Saved DAG adjacency matrix *.npy files

## Datasets
Nine public real‑world credit datasets are used in the paper:
`GiveMeSomeCredit`, `TaiwanCredit`, `CreditRisk`, `HomeEquityLoan`, `pclChinaCredit`,
`BankFull`, `SouthGermanCredit`, `TaiwanBankruptcy`, `PolishBankruptcy5`.

- Data sources: UCI Machine Learning Repository, Kaggle, DataFountain.
- Preprocessing rules (consistent with Section 4.1.1 in paper):
  1. Numerical features: standardized with `StandardScaler`.
  2. Categorical features: label‑encoded.
  3. Missing numerical values imputed with median; missing categorical values imputed with mode.
  4. Binary label: `y=1` denotes high‑risk sample (default / bankruptcy), `y=0` for low‑risk.
  5. Each CSV file uses last column as target label.
- Put all preprocessed `.csv` files under folder `Jdatasets/`.

## Hyper‑parameters
Default hyper‑parameters follow paper Section 4.1.3:
- Gate‑chain length $K = 8$
- Skip‑MLP hidden dimension $\(=32\)$
- Pre‑training epochs (skip‑branch only): $20$
- Joint training epochs: $40$
- Batch size: $64$
- Regularizer coefficients: $\beta=0.1,\ \gamma=0.005,\ \lambda_{DAG}=0.0003,\ \lambda_{CF}=0.01$
- Experiment setting: **3 repeats × 5‑fold cross‑validation**.

> Random seed base is set to `SEED_BASE=42` for reproducibility.
> Note: GPU execution may bring tiny floating‑point numeric jitter; run on CPU for exact reproducible numbers.


### Output artifacts
After execution, output files will be generated automatically:
1. `results_ccd_isi.csv`
> Aggregated test‑set metrics (mean and std over all repeats & folds): AUC, Precision, Recall, F1, Confidence, SelAcc@80, coverage‑accuracy curve results.

2. `counterfactual_cases.csv`
> Counterfactual intervention records on positive test samples, including effect magnitude and gate change statistics.

3. `interpretability_gate_order.csv`
> Assigned feature index / feature name for each gate in every fold.

4. `interpretability_gate_weights.csv`
> Gate‑level parameters: absolute feature weight, recurrent strength $v_{prev}$, bias term.

5. `interpretability_sample_contrib.csv`
> Per‑component logit decomposition for selected positive sample, including gate outputs, coefficients and individual contributions.

6. `interpretability_outputs/*.npy`
> Sub‑DAG adjacency matrix numpy file for each fold.

## Notes
1. If one fold encounters runtime error, the program will print error information and continue subsequent folds without interrupting the whole batch run.
2. All intermediate epoch training logs are suppressed; only final aggregated results are written to disk.
3. This is research‑oriented experimental code, not optimized for industrial production deployment.

## Citation
If you use this implementation in your work, please cite our paper once it is published.

# requirements.txt
torch>=2.2.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0

## Data Availability Statement
Source code is provided as supplementary material. Datasets are obtained from public repositories including UCI, Kaggle and DataFountain. Preprocessing details are described in Section 4.1.1.
