"""
CCD‑ISI Batch Runner — datasets × 10 repeats × 5 folds
Interpretability outputs: Gate ordering / Gate weights / DAG adjacency matrix / Sample‑wise contribution / Counterfactual
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import (
    roc_auc_score,
    f1_score, precision_score, recall_score, accuracy_score, matthews_corrcoef
)

# ============ Global Config ============
SEED_BASE = 42
N_REPEATS = 10
N_FOLDS   = 5
DATA_DIR  = r"Jdatasets"
INTERP_DIR = "interpretability_outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ============================================================
# 1. Dataset Loading
# ============================================================
def load_csv_dataset(data_dir, dataset_name, label_col=-1):
    filepath = f"{data_dir}/{dataset_name}.csv"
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
# 2~5. Model Definition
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
        self.confidence_weight = nn.Parameter(torch.ones(K) / K)
        self.confidence_bias = nn.Parameter(torch.zeros(1))

    def get_acyclic_penalty(self):
        A = torch.sigmoid(self.order_logits)
        return torch.sum(torch.mul(A, A.T) ** 2)

    def forward(self, X, tau=0.5, fixed_order=None):
        B = X.shape[0]
        if fixed_order is not None:
            sel_idx = fixed_order
        else:
            P = gumbel_sinkhorn(self.order_logits, tau=tau)
            sel_idx = torch.topk(P.sum(dim=0), k=self.K).indices
        g_prev = torch.ones(B, 1, device=X.device)
        gates_out = []
        for i, gate in enumerate(self.gates):
            x_it = X[:, sel_idx[i]:sel_idx[i]+1]
            g_t = gate(x_it, g_prev)
            gates_out.append(g_t)
            g_prev = g_t
        sum_weighted_g = sum(self.gate_weights[i] * gates_out[i] for i in range(self.K))
        logit = sum_weighted_g + self.skip(X) + self.logit_shift
        p = torch.sigmoid(logit)
        gate_stack = torch.cat(gates_out, dim=1)
        c = torch.sigmoid(
            (self.confidence_weight.unsqueeze(0) * gate_stack).sum(dim=1, keepdim=True)
            + self.confidence_bias
        )
        return p, gates_out, sel_idx, logit, c

    def counterfactual(self, X, feature_idx, delta=1.0):
        self.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=next(self.parameters()).device)
        with torch.no_grad():
            p_orig, gates_orig, _, _, c_orig = self.forward(X_t, tau=0.01)
        X_cf = X.copy()
        X_cf[:, feature_idx] += delta
        X_cf_t = torch.tensor(X_cf, dtype=torch.float32, device=next(self.parameters()).device)
        with torch.no_grad():
            p_cf, gates_cf, _, _, c_cf = self.forward(X_cf_t, tau=0.01)
        effect = (p_cf - p_orig).cpu().numpy().ravel()
        gates_orig_np = torch.cat(gates_orig, dim=1).cpu().numpy()
        gates_cf_np  = torch.cat(gates_cf,  dim=1).cpu().numpy()
        gate_change = np.abs(gates_cf_np - gates_orig_np).mean(axis=0)
        return effect, gate_change, c_orig.cpu().numpy().ravel(), c_cf.cpu().numpy().ravel()

# ============================================================
# 6. Evaluation Metrics
# ============================================================
def calc_metrics(y_true, y_score, th=0.5):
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
        "AUC":       roc_auc_score(y_true, y_score),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "Gmean":     gmean,
        "MCC":       mcc,
    }

def selective_accuracy(y_true, y_score, c, coverage=0.8):
    n_select = int(len(c) * coverage)
    if n_select == 0:
        return 0.0
    idx = np.argsort(c)[-n_select:]
    return accuracy_score(y_true[idx], (y_score[idx] > 0.5).astype(int))

def coverage_accuracy_curve(y_true, y_score, c, coverages=None):
    if coverages is None:
        coverages = np.arange(0.1, 1.01, 0.1)
    results = {}
    order = np.argsort(c)[::-1]
    for cov in coverages:
        n_select = int(len(c) * cov)
        if n_select == 0:
            results[round(cov, 1)] = 0.0
            continue
        idx = order[:n_select]
        results[round(cov, 1)] = accuracy_score(y_true[idx], (y_score[idx] > 0.5).astype(int))
    return results

# ============================================================
# 6b. Interpretability Extraction
# ============================================================
def extract_interpretability(model, Xte, yte, feat_names, fixed_order, ds_name, fold_tag):
    """
    Returns dict containing:
    - gate_order: list of (gate_i, feature_name, feature_idx)
    - gate_weights: list of (gate_i, feature_name, weight_abs)
    - dag_matrix: (K, K) numpy array
    - sample_contrib: dict for per‑component logit decomposition
    """
    model.eval()
    K = model.K
    device = next(model.parameters()).device

    sel_idx = fixed_order.cpu().numpy()
    gate_order = []
    for i in range(K):
        fi = int(sel_idx[i])
        fname = feat_names[fi] if fi < len(feat_names) else f"feat_{fi}"
        gate_order.append({"gate": i, "feature_idx": fi, "feature_name": fname})

    gate_weights = []
    with torch.no_grad():
        for i, gate in enumerate(model.gates):
            w_abs = float(torch.abs(gate.w_feat.weight).item())
            fi = int(sel_idx[i])
            fname = feat_names[fi] if fi < len(feat_names) else f"feat_{fi}"
            gate_weights.append({
                "gate": i,
                "feature_idx": fi,
                "feature_name": fname,
                "weight_abs": w_abs,
                "v_prev": float(torch.nn.functional.softplus(gate.v_prev_weight).item()),
                "bias": float(gate.bias.item()),
            })

    with torch.no_grad():
        A = torch.sigmoid(model.order_logits).cpu().numpy()
    sel = sel_idx
    dag_sub = A[np.ix_(sel, sel)]
    os.makedirs(INTERP_DIR, exist_ok=True)
    np.save(f"{INTERP_DIR}/{ds_name}_{fold_tag}_dag.npy", dag_sub)

    pos_idx = np.where(yte == 1)[0]
    if len(pos_idx) == 0:
        return {
            "gate_order": gate_order,
            "gate_weights": gate_weights,
            "dag_matrix_shape": dag_sub.shape,
            "sample_contrib": None,
        }
    sample_idx = pos_idx[0]
    x_single = torch.tensor(Xte[sample_idx:sample_idx+1], dtype=torch.float32, device=device)
    with torch.no_grad():
        _, gates, _, logit, _ = model(x_single, tau=0.01, fixed_order=fixed_order)

    contribs = []
    for i in range(K):
        c_i = float(model.gate_weights[i].item()) * float(gates[i].item())
        fi = int(sel_idx[i])
        fname = feat_names[fi] if fi < len(feat_names) else f"feat_{fi}"
        contribs.append({
            "gate": i,
            "feature_name": fname,
            "gate_output": float(gates[i].item()),
            "gate_coeff": float(model.gate_weights[i].item()),
            "contribution": c_i,
        })
    with torch.no_grad():
        skip_logit = model.skip(x_single).item()
    contribs.append({
        "gate": "skip",
        "feature_name": "skip_connection",
        "gate_output": None,
        "gate_coeff": None,
        "contribution": float(skip_logit),
    })
    contribs.append({
        "gate": "bias",
        "feature_name": "logit_shift",
        "gate_output": None,
        "gate_coeff": None,
        "contribution": float(model.logit_shift.item()),
    })
    total_logit = float(logit.item())
    sample_contrib = {
        "sample_idx": int(sample_idx),
        "true_label": int(yte[sample_idx]),
        "total_logit": total_logit,
        "total_prob": float(torch.sigmoid(torch.tensor(total_logit)).item()),
        "contributions": contribs,
    }
    return {
        "gate_order": gate_order,
        "gate_weights": gate_weights,
        "dag_matrix_shape": dag_sub.shape,
        "sample_contrib": sample_contrib,
    }

# ============================================================
# 7. Single Fold Training & Evaluation
# ============================================================
def train_one_fold(X, y, feat_names, tr_idx, val_idx, te_idx, seed,
                   K=8, SKIP_HIDDEN=32, EPOCH=80,
                   SKIP_PRE_EPOCH=20, BATCH_SIZE=64,
                   ds_name="unknown", fold_tag="R0F0"):
    set_seed(seed)
    Xtr_raw, ytr = X[tr_idx], y[tr_idx]
    Xval_raw, yval = X[val_idx], y[val_idx]
    Xte_raw, yte = X[te_idx], y[te_idx]
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr_raw).astype(np.float32)
    Xval = scaler.transform(Xval_raw).astype(np.float32)
    Xte = scaler.transform(Xte_raw).astype(np.float32)
    feat_dim = Xtr.shape[1]
    pos_rate = ytr.mean()
    pw = (1 - pos_rate) / (pos_rate + 1e-8)
    bias_reg_weight = 0.25 * min(pw, 5.0)
    tr_loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                           batch_size=BATCH_SIZE, shuffle=True)
    te_loader = DataLoader(TensorDataset(torch.from_numpy(Xte), torch.from_numpy(yte)), batch_size=1024)
    sw = torch.tensor([pw]).to(DEVICE)
    model = CCD_ISI(feat_dim=feat_dim, K=K, skip_hidden=SKIP_HIDDEN).to(DEVICE)

    # Skip‑branch pre‑training
    for gate in model.gates:
        for p in gate.parameters(): p.requires_grad = False
    model.order_logits.requires_grad = False
    model.gate_weights.requires_grad = False
    opt_skip = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=5e-4)
    for _ in range(SKIP_PRE_EPOCH):
        model.train()
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            p, *_ = model(Xb, tau=0.01)
            loss = nn.BCELoss()(p, yb.unsqueeze(-1))
            opt_skip.zero_grad(); loss.backward(); opt_skip.step()

    with torch.no_grad():
        W0 = model.skip[0].weight.data.cpu().numpy()
        imp = np.linalg.norm(W0, axis=0)
        topk = np.argsort(imp)[-K:][::-1].copy()
        gw_init = np.array([imp[i] for i in topk]) / max(np.array([imp[i] for i in topk]).mean(), 1e-8)
        model.gate_weights.data = torch.tensor(gw_init, dtype=torch.float32, device=DEVICE)
    fixed_order = torch.tensor(topk, device=DEVICE)

    for gate in model.gates:
        for p in gate.parameters(): p.requires_grad = True
    model.order_logits.requires_grad = True
    model.gate_weights.requires_grad = True

    # Joint full‑model training
    opt = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    for ep in range(EPOCH):
        model.train()
        tau = max(0.01, 0.5 * (1 - ep / EPOCH))
        for Xb, yb in tr_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            p, gates, sel, logit, c = model(Xb, tau=tau, fixed_order=fixed_order)
            dp = model.get_acyclic_penalty()
            loss = ccib_softcf_loss(p, gates, yb, logit, sample_weight=sw,
                                     mu=0.0003, dag_pen=dp, bias_reg_weight=bias_reg_weight)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    # Test‑set inference
    model.eval()
    all_p, all_c = [], []
    with torch.no_grad():
        for Xb, _ in te_loader:
            Xb = Xb.to(DEVICE)
            p, _, _, _, c = model(Xb, tau=0.01)
            all_p.append(p.cpu().numpy())
            all_c.append(c.cpu().numpy())
    te_score = np.concatenate(all_p).ravel()
    te_conf  = np.concatenate(all_c).ravel()
    m_full = calc_metrics(yte, te_score, th=0.5)
    m = {
        "AUC": m_full["AUC"],
        "Precision": m_full["Precision"],
        "Recall": m_full["Recall"],
        "F1": m_full["F1"],
    }
    m["Confidence"] = float(te_conf.mean())
    m["SelAcc@80"] = selective_accuracy(yte, te_score, te_conf, coverage=0.8)
    cov_curve = coverage_accuracy_curve(yte, te_score, te_conf)
    for cov, acc in cov_curve.items():
        m[f"Cov{int(cov*100)}"] = acc

    # Counterfactual case sampling
    pos_idx = np.where(yte == 1)[0]
    cf_records = []
    if len(pos_idx) >= 5:
        sample_indices = pos_idx[:5]
        with torch.no_grad():
            W0 = model.skip[0].weight.data.cpu().numpy()
        imp_all = np.abs(W0).mean(axis=0)
        top_feat = int(np.argmax(imp_all))
        feat_name = feat_names[top_feat] if top_feat < len(feat_names) else f"feat_{top_feat}"
        for si in sample_indices:
            sample = Xte[si:si+1]
            effect, gate_change, c_orig, c_cf = model.counterfactual(sample, top_feat, delta=1.0)
            cf_records.append({
                "feature_name": feat_name,
                "feature_idx": top_feat,
                "delta": 1.0,
                "effect": float(effect[0]),
                "gate_change_mean": float(np.mean(gate_change)),
                "c_orig": float(c_orig[0]),
                "c_cf": float(c_cf[0]),
                "c_change": float(c_cf[0] - c_orig[0]),
            })

    # Extract interpretability artifacts
    interp = extract_interpretability(
        model, Xte, yte, feat_names, fixed_order, ds_name, fold_tag
    )
    return m, cf_records, interp

# ============================================================
# Loss Function
# ============================================================
def ccib_softcf_loss(p, gates, y, logit, sample_weight=None,
                     beta=0.1, gamma=0.005, alpha=0.01,
                     mu=0.0003, dag_pen=0.0, bias_reg_weight=0.05):
    if sample_weight is not None:
        bce = (sample_weight * nn.BCELoss(reduction='none')(p, y.unsqueeze(-1))).mean()
    else:
        bce = nn.BCELoss()(p, y.unsqueeze(-1))
    info_causal = 0.0; info_fidelity = 0.0
    for t in range(len(gates)):
        cy = torch.cat([gates[t], y.unsqueeze(-1)], dim=1)
        cm = torch.cov(cy.T)
        info_causal += torch.abs(cm[0, 1]); info_fidelity += torch.var(gates[t])
    ccib_term = beta * info_causal + gamma * info_fidelity
    gate_entropy = 0.0
    for g in gates:
        gate_entropy += -(g * torch.log(g + 1e-8) + (1-g) * torch.log(1-g + 1e-8)).mean()
    loss_gate_var = -0.002 * gate_entropy
    kl_cf = 0.0; eps = 0.1
    for g in gates:
        q = g + 1e-8
        with torch.no_grad():
            noise = torch.rand_like(g)
        qe = (1-eps)*g + eps*noise + 1e-8
        kl_cf += torch.sum(q * (torch.log(q) - torch.log(qe)), dim=1).mean()
    loss_cf = alpha * kl_cf
    loss_bias_reg = bias_reg_weight * (logit.mean() ** 2)
    total = bce + ccib_term + loss_cf + loss_gate_var + mu * dag_pen + loss_bias_reg
    return total

if __name__ == "__main__":
    DATASETS = [
        "SouthGermanCredit",
    ]
    OUTPUT_CSV = "results_ccd_isi_final.csv"
    CF_CSV     = "counterfactual_cases.csv"
    INTERP_CSV = "interpretability_gate_order.csv"
    INTERP_WEIGHT_CSV = "interpretability_gate_weights.csv"
    INTERP_CONTRIB_CSV = "interpretability_sample_contrib.csv"
    OUTPUT_DIR = "batch_diagnostics"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(INTERP_DIR, exist_ok=True)
    K = 8
    SKIP_HIDDEN = 32
    EPOCH = 40
    SKIP_PRE_EPOCH = 20
    BATCH_SIZE = 64
    METRIC_NAMES = ["AUC", "Recall", "Precision", "F1", "Confidence", "SelAcc@80"]
    COV_COLS = [f"Cov{i}" for i in range(10, 110, 10)]
    CSV_COLS = ["Dataset", "Model"] + \
               [f"{m}_Mean" for m in METRIC_NAMES] + \
               [f"{m}_Std"  for m in METRIC_NAMES] + COV_COLS

    # Initialize csv header
    for f, cols in [
        (OUTPUT_CSV, CSV_COLS),
        (INTERP_CSV, ["Dataset", "Fold", "Gate", "Feature_Idx", "Feature_Name"]),
        (INTERP_WEIGHT_CSV, ["Dataset", "Fold", "Gate", "Feature_Idx", "Feature_Name", "Weight_Abs", "V_Prev", "Bias"]),
        (INTERP_CONTRIB_CSV, ["Dataset", "Fold", "Sample_Idx", "True_Label", "Total_Logit", "Total_Prob",
                              "Component", "Feature_Name", "Gate_Output", "Gate_Coeff", "Contribution"]),
    ]:
        if not os.path.exists(f):
            pd.DataFrame(columns=cols).to_csv(f, index=False)
    if not os.path.exists(CF_CSV):
        pd.DataFrame(columns=["Dataset", "Fold", "feature_name", "feature_idx",
                              "delta", "effect", "gate_change_mean",
                              "c_orig", "c_cf", "c_change"]).to_csv(CF_CSV, index=False)

    print(f"Start batch run. Device={DEVICE}, repeats={N_REPEATS}, folds={N_FOLDS}")

    for ds_name in DATASETS:
        print(f"\nProcessing dataset: {ds_name}")
        try:
            X, y, feat_names = load_csv_dataset(DATA_DIR, ds_name, label_col=-1)
        except FileNotFoundError:
            print(f"[SKIP] File not found for {ds_name}")
            continue
        ds_runs = []
        ds_cf_all = []
        ds_interp_order = []
        ds_interp_weight = []
        ds_interp_contrib = []
        for rep in range(N_REPEATS):
            rep_seed = SEED_BASE + rep * 1000
            set_seed(rep_seed)
            kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=rep_seed)
            for fold, (tr_val_idx, te_idx) in enumerate(kf.split(X, y)):
                tr_val_idx = tr_val_idx.copy()
                te_idx = te_idx.copy()
                n_tv = len(tr_val_idx)
                n_tr = int(0.875 * n_tv)
                idx_perm = np.random.permutation(n_tv).copy()
                tr_idx = tr_val_idx[idx_perm[:n_tr]].copy()
                val_idx = tr_val_idx[idx_perm[n_tr:]].copy()
                fold_seed = rep_seed + fold
                fold_tag = f"R{rep+1}F{fold+1}"
                try:
                    out, cf_records, interp = train_one_fold(
                        X, y, feat_names, tr_idx, val_idx, te_idx, fold_seed,
                        K=K, SKIP_HIDDEN=SKIP_HIDDEN, EPOCH=EPOCH,
                        SKIP_PRE_EPOCH=SKIP_PRE_EPOCH, BATCH_SIZE=BATCH_SIZE,
                        ds_name=ds_name, fold_tag=fold_tag
                    )
                except Exception as e:
                    print(f"[ERROR] {ds_name} {fold_tag}: {e}")
                    continue
                ds_runs.append(out)
                for rec in cf_records:
                    ds_cf_all.append({"Dataset": ds_name, "Fold": fold_tag, **rec})
                for go in interp["gate_order"]:
                    ds_interp_order.append({
                        "Dataset": ds_name, "Fold": fold_tag,
                        "Gate": go["gate"], "Feature_Idx": go["feature_idx"], "Feature_Name": go["feature_name"],
                    })
                for gw in interp["gate_weights"]:
                    ds_interp_weight.append({
                        "Dataset": ds_name, "Fold": fold_tag,
                        "Gate": gw["gate"], "Feature_Idx": gw["feature_idx"],
                        "Feature_Name": gw["feature_name"],
                        "Weight_Abs": gw["weight_abs"], "V_Prev": gw["v_prev"], "Bias": gw["bias"],
                    })
                if interp["sample_contrib"] is not None:
                    sc = interp["sample_contrib"]
                    for cpt in sc["contributions"]:
                        ds_interp_contrib.append({
                            "Dataset": ds_name, "Fold": fold_tag,
                            "Sample_Idx": sc["sample_idx"], "True_Label": sc["true_label"],
                            "Total_Logit": sc["total_logit"], "Total_Prob": sc["total_prob"],
                            "Component": str(cpt["gate"]), "Feature_Name": cpt["feature_name"],
                            "Gate_Output": cpt["gate_output"],
                            "Gate_Coeff": cpt["gate_coeff"],
                            "Contribution": cpt["contribution"],
                        })

        if ds_runs:
            row = {"Dataset": ds_name, "Model": "CCD‑ISI"}
            for m in METRIC_NAMES:
                vals = np.array([r[m] for r in ds_runs])
                row[f"{m}_Mean"] = round(float(vals.mean()), 4)
                row[f"{m}_Std"]  = round(float(vals.std()), 4)
            for cov_col in COV_COLS:
                vals = np.array([r[cov_col] for r in ds_runs])
                row[cov_col] = round(float(vals.mean()), 4)
            pd.DataFrame([row], columns=CSV_COLS).to_csv(OUTPUT_CSV, mode="a", index=False, header=False)
        if ds_cf_all:
            pd.DataFrame(ds_cf_all).to_csv(CF_CSV, mode="a", index=False, header=False)
        if ds_interp_order:
            pd.DataFrame(ds_interp_order).to_csv(INTERP_CSV, mode="a", index=False, header=False)
        if ds_interp_weight:
            pd.DataFrame(ds_interp_weight).to_csv(INTERP_WEIGHT_CSV, mode="a", index=False, header=False)
        if ds_interp_contrib:
            pd.DataFrame(ds_interp_contrib).to_csv(INTERP_CONTRIB_CSV, mode="a", index=False, header=False)
        print(f"✅ Finished dataset: {ds_name}, DAG artifacts saved to {INTERP_DIR}/")

    print("\nAll datasets complete. Output files generated.")
