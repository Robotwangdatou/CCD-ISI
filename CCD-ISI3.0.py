#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CCD-ISI v3.0  ---  Standalone main script
=========================================

Causal-Chain-Inspired Differentiable Information-Regularized Model for
Interpretable Credit Decision Support.

This file is fully self-contained: it has no dependency on any other local
.py module. All helper routines that used to be imported from
e03_calibration.py (calibration metrics, data-dir resolution) and from
check_dag_acyclicity.py (acyclicity diagnostic) are inlined below.

Data layout
-----------
Place the nine public credit datasets as CSV files (label column = last
column, or pass --label-col) in any ONE of the following locations, relative
to this script:

    ./data/Jdatasets/<Dataset>.csv      <- recommended
    ./data/<Dataset>.csv
    ./Jdatasets/<Dataset>.csv
    ./keel_raw/Jdatasets/<Dataset>.csv

or point --data_dir at the folder that contains them. The expected file
stems are defined in DATASET_FILE_MAP.

Usage
-----
    python ccd-isi.py                                   # all 9 datasets
    python ccd-isi.py --smoke                           # quick sanity run
    python ccd-isi.py --datasets SouthGermanCredit,TaiwanBank
    python ccd-isi.py --data_dir /path/to/csv_folder

Protocol: 3 repeats x 5 folds, KFold(shuffle=True, seed=42+rep*1000),
tr/val = 87.5%/12.5% of the outer training part, then the final training set =
tr + val. StandardScaler is fitted on the training part only. Metrics are
computed at the fixed threshold 0.5. Calibration (Brier/ECE/MCE/slope/
intercept) uses all out-of-fold test predictions pooled.

Reference implementation: CCD-ISI3.0-PathA-C6-BATCH (ORDER_MODE = skiporder).
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score, matthews_corrcoef
)

# ============================================================
# Paths  (all relative to this script -- nothing is hard-coded)
# ============================================================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

_DATA_DIR_CANDIDATES = [
    os.path.join(_THIS_DIR, "data", "Jdatasets"),
    os.path.join(_THIS_DIR, "data"),
    os.path.join(_THIS_DIR, "Jdatasets"),
    os.path.join(_THIS_DIR, "keel_raw", "Jdatasets"),
    _THIS_DIR,
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Hyper-parameters (identical to CCD-ISI3.0-PathA-C6-BATCH) ----
SEED_BASE = 42            # C6-BATCH line 34
N_REPEATS = 3             # line 35
N_FOLDS = 5               # line 36
K = 8                     # line 37
SKIP_HIDDEN = 32          # line 38
EPOCH = 40                # line 39
SKIP_PRE_EPOCH = 20       # line 40
BATCH_SIZE = 64           # line 41
ORDER_MODE = 'skiporder'  # line 42: inference ordering = descending skip_norm
LR = 5e-4                 # line 43
ORDER_LR = 5e-3           # line 44
CCIB_BETA = 0.1           # ccib_softcf_loss default beta (line 488)
CCIB_GAMMA = 0.005        # line 488
L_CF_ALPHA = 0.01         # line 488
ENTROPY_LAMBDA = 0.002    # line 505: loss_gate_var = -0.002 * gate_entropy
DAG_MU = 0.0003           # line 516: mu * dag_pen
BIAS_REG_SCALE = 0.25     # line 375: bias_reg_weight = 0.25 * min(pw, 5.0)
TH = 0.5

ALL_DATASETS = [
    "SouthGermanCredit", "GiveMeSomeCredit", "HomeEquityLoan",
    "Polish_Bankruptcy5", "pcl", "TaiwanBank", "TaiwanCredit",
    "bank-full", "CreditRisk",
]

# Dataset name -> CSV file stem (C6-BATCH lines 74-84)
DATASET_FILE_MAP = {
    "bank-full": "bank-full", "CreditRisk": "credit_risk_dataset",
    "GiveMeSomeCredit": "give me some credit", "HomeEquityLoan": "HomeEquityLoan",
    "pcl": "pcl China Credit", "Polish_Bankruptcy5": "polish_Bankruptcy5",
    "SouthGermanCredit": "SouthGermanCredit", "TaiwanBank": "taiwan_bankruptcy",
    "TaiwanCredit": "taiwan_credit",
}


# ============================================================
# Data-dir resolution  (inlined from e03_calibration.py)
# ============================================================
def resolve_data_dir(preferred=None):
    """Return the first directory that actually contains SouthGermanCredit.csv.

    Searched order: --data_dir if given, then the script-relative candidates.
    """
    probe_name = "SouthGermanCredit.csv"
    candidates = ([preferred] if preferred else []) + _DATA_DIR_CANDIDATES
    tried = []
    for cand in candidates:
        if not cand:
            continue
        probe = os.path.join(cand, probe_name)
        tried.append(probe)
        if os.path.exists(probe):
            return os.path.abspath(cand)
    raise FileNotFoundError(
        "找不到数据集目录（未找到 %s）。已尝试:\n  %s\n"
        "请把 CSV 放到 ./data/Jdatasets/ 下，或用 --data_dir 指定目录。"
        % (probe_name, "\n  ".join(tried)))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_csv_dataset(data_dir, dataset_name, label_col=-1):
    """Source: C6-BATCH lines 97-116 (line-for-line identical)"""
    fname = DATASET_FILE_MAP.get(dataset_name, dataset_name)
    filepath = os.path.join(data_dir, f"{fname}.csv")
    df = pd.read_csv(filepath)
    if isinstance(label_col, str):
        y_raw = df[label_col].values
        X = df.drop(columns=[label_col]).values.astype(np.float32)
    elif label_col == -1:
        X = df.iloc[:, :-1].values.astype(np.float32)
        y_raw = df.iloc[:, -1].values
    else:
        X = df.drop(columns=[df.columns[label_col]]).values.astype(np.float32)
        y_raw = df.iloc[:, label_col].values
    unique_labels = np.unique(y_raw)
    if len(unique_labels) == 2:
        label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
        y = np.array([label_map[v] for v in y_raw], dtype=np.float32)
    else:
        y = (y_raw == unique_labels[0]).astype(np.float32)
    return X, y, list(df.columns[:-1])


# ============================================================
# Calibration metrics  (inlined from e03_calibration.py)
# ============================================================
def brier_score(y, p):
    return float(np.mean((p - y) ** 2))


def _bin_assignment(p, n_bins=10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    edges[-1] += 1e-6  # put p == 1 into the last bin
    return np.digitize(p, edges) - 1


def ece_score(y, p, n_bins=10):
    """Expected calibration error: sum_b (n_b/N) * |mean(p)_b - mean(y)_b|"""
    bins = _bin_assignment(p, n_bins)
    total = 0.0
    N = len(y)
    for b in range(n_bins):
        mask = bins == b
        nb = mask.sum()
        if nb == 0:
            continue
        total += (nb / N) * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def mce_score(y, p, n_bins=10):
    """Maximum calibration error"""
    bins = _bin_assignment(p, n_bins)
    worst = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.sum() == 0:
            continue
        worst = max(worst, abs(p[mask].mean() - y[mask].mean()))
    return float(worst)


def reliability_curve(y, p, n_bins=10):
    """Reliability curve: per-bin centre, empirical positive rate, count"""
    bins = _bin_assignment(p, n_bins)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.sum() == 0:
            continue
        rows.append({
            "Bin": b,
            "BinCenter": round(float((b + 0.5) / n_bins), 3),
            "BinFreq": round(float(y[mask].mean()), 4),
            "BinCount": int(mask.sum()),
        })
    return rows


def logit_calibration(y, p):
    """Logit-space calibration regression: slope, intercept (1, 0 = perfect)"""
    p_c = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p_c / (1 - p_c)).reshape(-1, 1)
    lr = LogisticRegression(max_iter=1000).fit(z, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


# ============================================================
# Acyclicity diagnostic  (inlined from check_dag_acyclicity.py)
# ============================================================
def check_dag_acyclicity(order_logits, threshold=0.5):
    """Check whether the graph induced by order_logits is acyclic."""
    with torch.no_grad():
        L = order_logits.detach().cpu().numpy()
        A = 1.0 / (1.0 + np.exp(-L))  # sigmoid -> adjacency weights
        d = A.shape[0]

        A_bin = (A > threshold).astype(np.float32)

        # cycle check: if A^k[i,i] > 0 there is a cycle of length k from i
        A_power = A_bin.copy()
        max_cycle_len = 0
        cycles_found = []

        for k in range(2, d + 1):
            A_power = A_power @ A_bin
            diag = np.diag(A_power)
            if np.any(diag > 0):
                cycle_nodes = np.where(diag > 0)[0].tolist()
                max_cycle_len = k
                cycles_found.append((k, cycle_nodes))

        upper_tri = np.triu(A_bin, k=1).sum()   # i -> j, j > i (forward edges)
        lower_tri = np.tril(A_bin, k=-1).sum()  # i -> j, j < i (backward edges)
        bidirectional = 0
        for i in range(d):
            for j in range(i + 1, d):
                if A_bin[i, j] > 0 and A_bin[j, i] > 0:
                    bidirectional += 1

        avg_weight = A.mean()
        max_weight = A.max()

        return {
            "n_features": d,
            "max_cycle_length": max_cycle_len,
            "has_global_cycle": max_cycle_len > 0,
            "cycles_found": cycles_found,
            "forward_edges_upper_tri": int(upper_tri),
            "backward_edges_lower_tri": int(lower_tri),
            "bidirectional_edges": int(bidirectional),
            "avg_edge_weight": round(float(avg_weight), 4),
            "max_edge_weight": round(float(max_weight), 4),
        }


def print_dag_report(result, dataset_name=""):
    print("=" * 60)
    print(f"DAG Acyclicity Check — {dataset_name}")
    print("=" * 60)
    print(f"  Number of features (d):     {result['n_features']}")
    print(f"  Max cycle length:            {result['max_cycle_length']}")
    print(f"  Has global cycle:            {result['has_global_cycle']}")
    if result['cycles_found']:
        print(f"  Cycles found:")
        for k, nodes in result['cycles_found']:
            print(f"    - length {k}: nodes {nodes}")
    print(f"  Forward edges (upper tri):   {result['forward_edges_upper_tri']}")
    print(f"  Backward edges (lower tri):  {result['backward_edges_lower_tri']}")
    print(f"  Bidirectional edges:         {result['bidirectional_edges']}")
    print(f"  Average edge weight:         {result['avg_edge_weight']}")
    print(f"  Max edge weight:             {result['max_edge_weight']}")
    print("=" * 60)
    if result['has_global_cycle']:
        print("  WARNING: Matrix is NOT acyclic.")
    else:
        print("  OK: Matrix is acyclic (no cycles of length >= 2).")
    print("=" * 60)


# ============================================================
# Model  (source: C6-BATCH lines 122-239, line-for-line identical)
# ============================================================
class CausalGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_feat = nn.Linear(1, 1)
        self.v_prev_weight = nn.Parameter(torch.zeros(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x_feat, g_prev):
        v_prev = torch.nn.functional.softplus(self.v_prev_weight)
        out = self.w_feat(x_feat) + v_prev * g_prev + self.bias
        return torch.sigmoid(out)


def gumbel_sinkhorn(logits, tau):
    g = -torch.log(-torch.log(torch.rand_like(logits) + 1e-10) + 1e-10)
    z = (logits + g) / tau
    for _ in range(10):
        z = z - torch.logsumexp(z, dim=1, keepdim=True)
        z = z - torch.logsumexp(z, dim=0, keepdim=True)
    return torch.exp(z)


class CCD_ISI(nn.Module):
    def __init__(self, feat_dim, K=8, skip_hidden=32):
        super().__init__()
        self.feat_dim = feat_dim
        self.K = K
        init_logits = torch.zeros(feat_dim, feat_dim)
        for i in range(feat_dim - 1):
            init_logits[i + 1, i] = 2.0
        self.order_logits = nn.Parameter(init_logits)
        self.gates = nn.ModuleList([CausalGate() for _ in range(K)])
        self.gate_weights = nn.Parameter(torch.randn(K) * 0.1 + 0.5)
        self.logit_shift = nn.Parameter(torch.tensor([0.5]))
        self.skip = nn.Sequential(
            nn.Linear(feat_dim, skip_hidden), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(skip_hidden, 1))

    def get_acyclic_penalty(self):
        A = torch.sigmoid(self.order_logits)
        return torch.sum(torch.mul(A, A.T) ** 2)

    def get_fixed_order(self, mode='c6', K=None):
        """C6-BATCH lines 166-189; ORDER_MODE='skiporder' = scheme C"""
        if K is None:
            K = self.K
        device = self.order_logits.device
        with torch.no_grad():
            A = torch.sigmoid(self.order_logits)
            in_deg = A.sum(dim=0).cpu().numpy()          # (d,)
            if mode == 'skiporder':
                W0 = self.skip[0].weight.data.cpu().numpy()
                imp = np.linalg.norm(W0, axis=0)
                order = torch.tensor(np.argsort(imp)[-K:][::-1].copy(), device=device)
            elif mode == 'in_degree':
                order = torch.argsort(torch.from_numpy(in_deg))[:K].to(device)
            else:
                raise ValueError(f"unknown mode: {mode}")
        return order

    def forward(self, X, tau=0.5, fixed_order=None):
        B = X.shape[0]
        gates_out = []
        g_prev = torch.ones(B, 1, device=X.device)
        if fixed_order is not None:
            sel_idx = fixed_order
            for i, gate in enumerate(self.gates):
                x_it = X[:, sel_idx[i]:sel_idx[i] + 1]
                g_t = gate(x_it, g_prev)
                gates_out.append(g_t)
                g_prev = g_t
        else:
            P = gumbel_sinkhorn(self.order_logits, tau=tau)
            soft_feat = torch.einsum('tj,bj->bt', P[:self.K], X)
            for i, gate in enumerate(self.gates):
                x_it = soft_feat[:, i:i + 1]
                g_t = gate(x_it, g_prev)
                gates_out.append(g_t)
                g_prev = g_t
            with torch.no_grad():
                # expected position ranking: score_i = sum_j j * P_{i,j}
                col_idx = torch.arange(1, P.shape[1] + 1, dtype=P.dtype, device=P.device)
                score = P @ col_idx  # (d,) expected position per feature
                sel_idx = torch.topk(-score, self.K).indices  # top-K features

        sum_weighted_g = sum(self.gate_weights[i] * gates_out[i] for i in range(self.K))
        logit = sum_weighted_g + self.skip(X) + self.logit_shift
        p = torch.sigmoid(logit)
        return p, gates_out, sel_idx, logit


def ccib_softcf_loss(p, gates, y, logit, sample_weight=None,
                     beta=0.1, gamma=0.005, alpha=0.01,
                     mu=0.0003, dag_pen=0.0, bias_reg_weight=0.05):
    """Source: C6-BATCH lines 487-517, line-for-line identical"""
    if sample_weight is not None:
        bce = (sample_weight * nn.BCELoss(reduction='none')(p, y.unsqueeze(-1))).mean()
    else:
        bce = nn.BCELoss()(p, y.unsqueeze(-1))
    info_causal = 0.0
    info_fidelity = 0.0
    for t in range(len(gates)):
        cy = torch.cat([gates[t], y.unsqueeze(-1)], dim=1)
        cm = torch.cov(cy.T)
        info_causal += torch.abs(cm[0, 1])
        info_fidelity += torch.var(gates[t])
    ccib_term = beta * info_causal - gamma * info_fidelity
    gate_entropy = 0.0
    for g in gates:
        gate_entropy += -(g * torch.log(g + 1e-8) + (1 - g) * torch.log(1 - g + 1e-8)).mean()
    loss_gate_var = -0.002 * gate_entropy
    kl_cf = 0.0
    eps = 0.1
    for g in gates:
        q = g + 1e-8
        with torch.no_grad():
            noise = torch.rand_like(g)
        qe = (1 - eps) * g + eps * noise + 1e-8
        kl_cf += torch.sum(q * (torch.log(q) - torch.log(qe)), dim=1).mean()
    loss_cf = alpha * kl_cf
    loss_bias_reg = bias_reg_weight * (logit.mean() ** 2)
    total = bce + ccib_term + loss_cf + loss_gate_var + mu * dag_pen + loss_bias_reg
    return total


def calc_metrics(y_true, y_score, th=0.5):
    """Source: C6-BATCH lines 245-262, consistent with the E03B baselines"""
    y_pred = (y_score > th).astype(int)
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    rec_neg = tn / (tn + fp + 1e-8)
    rec_pos = tp / (tp + fn + 1e-8)
    gmean = np.sqrt(rec_pos * rec_neg)
    mcc = matthews_corrcoef(y_true, y_pred)
    return {
        "AUC": roc_auc_score(y_true, y_score),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Gmean": gmean,
        "MCC": mcc,
    }


# ============================================================
# Single-fold training  (C6-BATCH lines 360-481; only change:
# training set = tr ∪ val, matching the E03B protocol)
# ============================================================
def train_one_fold(X, y, trn_idx, te_idx, seed,
                   epochs=EPOCH, skip_pre_epochs=SKIP_PRE_EPOCH,
                   batch_size=BATCH_SIZE, lr=LR, order_lr=ORDER_LR):
    set_seed(seed)
    Xtrn_raw, ytrn = X[trn_idx], y[trn_idx]
    Xte_raw, yte = X[te_idx], y[te_idx]
    scaler = StandardScaler()                                  # fit on train only
    Xtrn = scaler.fit_transform(Xtrn_raw).astype(np.float32)
    Xte = scaler.transform(Xte_raw).astype(np.float32)
    feat_dim = Xtrn.shape[1]
    pos_rate = ytrn.mean()
    pw = (1 - pos_rate) / (pos_rate + 1e-8)
    bias_reg_weight = 0.25 * min(pw, 5.0)                      # C6-BATCH line 375
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(Xtrn), torch.from_numpy(ytrn)),
                           batch_size=batch_size, shuffle=True)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte)),
                           batch_size=1024)
    sw = torch.tensor([pw]).to(DEVICE)
    model = CCD_ISI(feat_dim=feat_dim, K=K, skip_hidden=SKIP_HIDDEN).to(DEVICE)

    # ---- Stage 1: skip-branch pre-training (gate / order_logits frozen) ----
    for gate in model.gates:
        for p in gate.parameters():
            p.requires_grad = False
    model.order_logits.requires_grad = False
    model.gate_weights.requires_grad = False
    opt_skip = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    for _ in range(skip_pre_epochs):
        model.train()
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            p, *_ = model(Xb, tau=0.01)
            loss = nn.BCELoss()(p, yb.unsqueeze(-1))
            opt_skip.zero_grad(); loss.backward(); opt_skip.step()

    # ---- gate_weights numeric-prior init (skip-norm top-K magnitudes) ----
    with torch.no_grad():
        W0 = model.skip[0].weight.data.cpu().numpy()
        imp = np.linalg.norm(W0, axis=0)
        topk_idx = np.argsort(imp)[-K:][::-1]
        gw_init = imp[topk_idx] / max(imp[topk_idx].mean(), 1e-8)
        model.gate_weights.data = torch.tensor(gw_init, dtype=torch.float32, device=DEVICE)

    # ---- Stage 2: joint training (GS active, order_logits prediction-driven) ----
    for gate in model.gates:
        for p in gate.parameters():
            p.requires_grad = True
    model.order_logits.requires_grad = True
    model.gate_weights.requires_grad = True
    opt = optim.Adam([
        {'params': model.order_logits, 'lr': order_lr},
        {'params': [p for n, p in model.named_parameters() if n != 'order_logits'],
         'lr': lr},
    ], weight_decay=1e-5)
    for ep in range(epochs):
        model.train()
        tau = max(0.01, 0.5 * (1 - ep / epochs))
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            p, gates, sel, logit = model(Xb, tau=tau)
            dp = model.get_acyclic_penalty()
            loss = ccib_softcf_loss(p, gates, yb, logit, sample_weight=sw,
                                    mu=DAG_MU, dag_pen=dp,
                                    bias_reg_weight=bias_reg_weight)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    # ---- Freeze ordering (scheme C = skiporder) -> inference ----
    fixed_order = model.get_fixed_order(mode=ORDER_MODE)
    model.eval()
    all_p = []
    with torch.no_grad():
        for Xb, _ in te_loader:
            Xb = Xb.to(DEVICE)
            p, _, _, _ = model(Xb, tau=0.01, fixed_order=fixed_order)
            all_p.append(p.cpu().numpy())
    te_score = np.concatenate(all_p).ravel()
    return yte, te_score, model


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="CCD-ISI v3.0 unified-protocol run")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--datasets", type=str, default="")
    parser.add_argument("--data_dir", type=str, default="",
                        help="folder containing the CSV files (else auto-resolved)")
    parser.add_argument("--out_dir", type=str, default="",
                        help="where to write result CSV (default: current dir)")
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--epochs", type=int, default=EPOCH)
    parser.add_argument("--skip-pre", type=int, default=SKIP_PRE_EPOCH)
    parser.add_argument("--label-col", default="-1",
                        help="label column index or name (default: last column)")
    args = parser.parse_args()

    label_col = args.label_col
    try:
        label_col = int(label_col)
    except ValueError:
        pass

    datasets = ([x.strip() for x in args.datasets.split(",") if x.strip()]
                or (["SouthGermanCredit"] if args.smoke else ALL_DATASETS))
    repeats = 1 if args.smoke else args.repeats
    folds = 2 if args.smoke else args.folds

    data_dir = resolve_data_dir(args.data_dir or None)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else ""

    print("=" * 76)
    print(f" CCD-ISI v3.0 | 统一协议运行 | {len(datasets)} 数据集 | "
          f"ORDER_MODE={ORDER_MODE}（方案 C）")
    print(f" 协议: {repeats} repeats x {folds} folds KFold(seed=42+rep*1000), "
          f"tr/val=87.5%/12.5%, 训练集=tr+val")
    print(f" 超参: K={K} SKIP_HIDDEN={SKIP_HIDDEN} EPOCH={args.epochs} "
          f"SKIP_PRE={args.skip_pre} BATCH={BATCH_SIZE} LR={LR} ORDER_LR={ORDER_LR}")
    print(f" CCIB: beta={CCIB_BETA} gamma={CCIB_GAMMA} entropy={ENTROPY_LAMBDA} "
          f"L_CF={L_CF_ALPHA} DAG_mu={DAG_MU} bias_reg=0.25*min(pw,5)")
    print(f" Data dir: {data_dir}")
    print(f" Device: {DEVICE}")
    print("=" * 76)

    # Legacy paper numbers for side-by-side comparison (optional file)
    old_map = {}
    try:
        ccd_old = pd.read_csv(os.path.join(_THIS_DIR, "results_mean_std0819.csv"))
        d2k = {"taiwan_credit": "TaiwanCredit", "polish_bankruptcy5": "Polish_Bankruptcy5",
               "taiwan_bankruptcy": "TaiwanBank", "bank-full": "bank-full",
               "give me some credit": "GiveMeSomeCredit", "pcl China Credit": "pcl",
               "HomeEquityLoan": "HomeEquityLoan", "credit_risk_dataset": "CreditRisk",
               "SouthGermanCredit": "SouthGermanCredit"}
        ccd_old["Ds"] = ccd_old["Dataset"].map(d2k)
        for _, r in ccd_old.set_index("Ds").iterrows():
            old_map[r.name] = (r["F1_Mean"], r["Precision_Mean"], r["AUC_Mean"])
    except Exception:
        pass

    perf_rows, cal_rows, curve_rows = [], [], []
    for ds in datasets:
        print(f"\n===== {ds} =====", flush=True)
        try:
            X, y, _ = load_csv_dataset(data_dir, ds, label_col=label_col)
        except FileNotFoundError:
            print(f"[SKIP] File not found: {ds}")
            continue
        print(f"  样本 {X.shape[0]} x 特征 {X.shape[1]}, 正类率 {y.mean():.4f}")
        run_metrics, pooled = [], {"y": [], "p": []}
        t0 = time.time()
        for rep in range(repeats):
            rep_seed = SEED_BASE + rep * 1000
            set_seed(rep_seed)
            kf = KFold(n_splits=folds, shuffle=True, random_state=rep_seed)
            for fold, (tr_val_idx, te_idx) in enumerate(kf.split(X, y)):
                tr_val_idx = tr_val_idx.copy()
                te_idx = te_idx.copy()
                n_tv = len(tr_val_idx)
                n_tr = int(0.875 * n_tv)
                idx_perm = np.random.permutation(n_tv).copy()
                tr_idx = tr_val_idx[idx_perm[:n_tr]].copy()
                val_idx = tr_val_idx[idx_perm[n_tr:]].copy()
                trn_idx = np.concatenate([tr_idx, val_idx])    # tr+val (E03B protocol)
                fold_seed = rep_seed + fold
                yte, te_score, model = train_one_fold(
                    X, y, trn_idx, te_idx, fold_seed,
                    epochs=args.epochs, skip_pre_epochs=args.skip_pre)
                # Acyclicity diagnostic (first rep / first fold only)
                if rep == 0 and fold == 0:
                    dag_result = check_dag_acyclicity(model.order_logits)
                    print_dag_report(dag_result, dataset_name=ds)
                pooled["y"].append(yte)
                pooled["p"].append(te_score)
                run_metrics.append(calc_metrics(yte, te_score))
                m = run_metrics[-1]
                print(f"  [R{rep+1}F{fold+1}] F1={m['F1']:.4f} AUC={m['AUC']:.4f} "
                      f"Gmean={m['Gmean']:.4f}", flush=True)
        el = time.time() - t0

        R = pd.DataFrame(run_metrics)
        row = {"Dataset": ds, "Model": "CCD-ISI", "Runs": len(R)}
        for col in ["AUC", "Precision", "Recall", "F1", "Gmean", "MCC"]:
            row[f"{col}_Mean"] = round(float(R[col].mean()), 4)
            row[f"{col}_Std"] = round(float(R[col].std(ddof=1)), 4)
        perf_rows.append(row)
        o = old_map.get(ds)
        o_s = f" (旧: F1={o[0]:.4f} P={o[1]:.4f} AUC={o[2]:.4f})" if o else ""
        print(f"  CCD-ISI F1={row['F1_Mean']:.4f}±{row['F1_Std']:.4f} "
              f"AUC={row['AUC_Mean']:.4f} Gmean={row['Gmean_Mean']:.4f} "
              f"MCC={row['MCC_Mean']:.4f}{o_s}  ({el:.0f}s)")

        # Calibration (pooled OOF)
        y_all = np.concatenate(pooled["y"])
        p_all = np.concatenate(pooled["p"])
        slope, intercept = logit_calibration(y_all, p_all)
        cal_rows.append({
            "Dataset": ds, "Model": "CCD-ISI", "N": len(y_all),
            "Brier": round(brier_score(y_all, p_all), 4),
            "ECE": round(ece_score(y_all, p_all), 4),
            "MCE": round(mce_score(y_all, p_all), 4),
            "Slope": round(slope, 4),
            "Intercept": round(intercept, 4),
        })
        curve_rows.extend([{"Dataset": ds, "Model": "CCD-ISI", **r}
                           for r in reliability_curve(y_all, p_all)])

    if not perf_rows:
        sys.exit(1)

    pref = ("smoke_" if args.smoke else "") + "ccd_isi_"
    def _out(name):
        return os.path.join(out_dir, name) if out_dir else name

    pd.DataFrame(perf_rows).to_csv(_out(f"{pref}table.csv"), index=False)
    pd.DataFrame(cal_rows).to_csv(_out(f"{pref}calibration.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(_out(f"{pref}reliability_curves.csv"), index=False)

    agg = pd.DataFrame([{c: r[c] for c in ["F1_Mean", "Precision_Mean", "AUC_Mean",
                                            "Gmean_Mean", "MCC_Mean"]}
                        for r in perf_rows]).mean().round(4)
    pd.DataFrame([{"Model": "CCD-ISI", **agg.to_dict()}]).to_csv(
        _out(f"{pref}agg.csv"), index=False)
    print(f"\n===== {len(perf_rows)} 数据集汇总（CCD-ISI 行）=====")
    print(f"  CCD-ISI F1={agg['F1_Mean']:.4f} Precision={agg['Precision_Mean']:.4f} "
          f"AUC={agg['AUC_Mean']:.4f} Gmean={agg['Gmean_Mean']:.4f} MCC={agg['MCC_Mean']:.4f}")
    if old_map:
        o_f1 = np.mean([v[0] for v in old_map.values()])
        o_pr = np.mean([v[1] for v in old_map.values()])
        o_au = np.mean([v[2] for v in old_map.values()])
        print(f"  论文旧数字（in_degree, tr-only）: F1={o_f1:.4f} P={o_pr:.4f} "
              f"AUC={o_au:.4f}  <- 新数字以此为准")

    print(f"\n保存: {pref}table.csv / {pref}agg.csv / "
          f"{pref}calibration.csv / {pref}reliability_curves.csv")
    print("[口径] 训练集=tr+val；标准化只拟合训练集；指标 calc_metrics(th=0.5)。")
    print("[口径] 校准（Brier/ECE/MCE/Slope/Intercept）= 全部 OOF 测试预测池化。")


if __name__ == "__main__":
    main()
