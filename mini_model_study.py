#!/usr/bin/env python
"""
MiniParT three-class classifier (Hbb / Hcc / QCD) from CMS 2016 UL NanoAODSIM.

Physics-driven variable study with pairwise (dijet) interactions.
Four model variants (V1 node-only, V2 concat, V3 additive bias, V4 both).

Deliverables per variant: multi-class ROC (roc_V{n}.png) and normalized
confusion matrix (cm_V{n}.png), plus a summary comparison and a PDF report.

Run:  python mini_model_study.py
"""
import os
import glob
import random
import textwrap
import warnings

import numpy as np
import pandas as pd
import awkward as ak
import uproot

import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, accuracy_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Global configuration
# --------------------------------------------------------------------------
BASE_SEED = 42
EXTRA_SEEDS = [0, 1, 7, 123]
ALL_SEEDS = [0, 1, 7, 42, 123]

MAX_KEEP_PER_CLASS = 50000   # cap selected events read per class (before balancing)
EPOCHS = 30
BATCH = 512
PATIENCE = 5

# Dataset folder -> (label, class name)
DATASETS = {
    "data/67645": (0, "ttHTobb (Hbb)"),   # ttH->bb
    "data/67651": (1, "ttHTocc (Hcc)"),   # ttH->cc
    "data/63242": (2, "QCD (bcToE)"),     # QCD
}
CLASS_NAMES = ["Hbb", "Hcc", "QCD"]
VARIANT_DESC = {
    1: "node-only",
    2: "node + pairwise (concat)",
    3: "node + pairwise (attn bias)",
    4: "node + pairwise (concat + bias)",
}

# Branches to read
READ_BRANCHES = [
    "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_jetId",
    "Jet_nConstituents", "Jet_chHEF", "Jet_neHEF",
    "Jet_puId", "Jet_qgl", "Jet_chEmEF",
]

NODE_FEATURE_NAMES = [
    "log_pt", "eta", "phi", "log_mass",
    "nConstituents", "chHEF", "neHEF",
    "puId", "qgl", "chEmEF",
]
PAIR_FEATURE_NAMES = [
    "log_Delta", "log_kT", "log_z", "log_m2",
    "log_dijet_pt", "dijet_eta", "delta_eta", "delta_phi", "pt_balance",
]

EPS = 1e-6


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# Step 0/1/2 : data loading + feature construction
# --------------------------------------------------------------------------
def read_two_jets(folder, cap):
    """Read ROOT files in `folder`, select good jets, return per-event arrays
    of the two leading selected jets. Stops once `cap` events are collected."""
    files = sorted(glob.glob(os.path.join(folder, "*.root")))
    collected = {b: [] for b in READ_BRANCHES}
    n_have = 0
    for fp in files:
        if n_have >= cap:
            break
        try:
            with uproot.open(fp) as f:
                tree = f["Events"]
                for arrays in tree.iterate(READ_BRANCHES, library="ak", step_size="200 MB"):
                    good = (
                        (arrays["Jet_pt"] > 30)
                        & (abs(arrays["Jet_eta"]) < 2.4)
                        & (arrays["Jet_jetId"] >= 2)
                    )
                    njet = ak.sum(good, axis=1)
                    ev = njet >= 2
                    if ak.sum(ev) == 0:
                        continue
                    for b in READ_BRANCHES:
                        sel = arrays[b][good][ev]      # jets pass cut, events keep >=2
                        two = sel[:, :2]               # leading two (pt-ordered)
                        collected[b].append(ak.to_numpy(two))
                    n_have += int(ak.sum(ev))
                    if n_have >= cap:
                        break
        except Exception as e:
            print(f"  [warn] skipping {os.path.basename(fp)}: {e}")
    out = {b: np.concatenate(collected[b], axis=0)[:cap] for b in READ_BRANCHES}
    return out


def build_features(j):
    """Given dict of (N,2) arrays, build (N,20) node and (N,9) pair features."""
    pt = j["Jet_pt"].astype(np.float64)
    eta = j["Jet_eta"].astype(np.float64)
    phi = j["Jet_phi"].astype(np.float64)
    mass = j["Jet_mass"].astype(np.float64)

    # ---- node features (per jet) ----
    log_pt = np.log(np.clip(pt, EPS, None))
    log_mass = np.log(np.clip(mass, 0.1, None))
    nConst = j["Jet_nConstituents"].astype(np.float64)
    chHEF = j["Jet_chHEF"].astype(np.float64)
    neHEF = j["Jet_neHEF"].astype(np.float64)
    puId = j["Jet_puId"].astype(np.float64)
    qgl = j["Jet_qgl"].astype(np.float64)
    qgl = np.where(np.isfinite(qgl) & (qgl >= 0), qgl, -1.0)   # missing -> -1
    chEmEF = j["Jet_chEmEF"].astype(np.float64)

    # per-jet stack: (N,2,10)
    per_jet = np.stack(
        [log_pt, eta, phi, log_mass, nConst, chHEF, neHEF, puId, qgl, chEmEF],
        axis=-1,
    )
    node = per_jet.reshape(per_jet.shape[0], -1)   # (N,20): jet1 feats then jet2 feats

    # ---- pairwise features ----
    pt1, pt2 = pt[:, 0], pt[:, 1]
    eta1, eta2 = eta[:, 0], eta[:, 1]
    phi1, phi2 = phi[:, 0], phi[:, 1]
    m1, m2 = mass[:, 0], mass[:, 1]

    dphi = np.abs(phi1 - phi2)
    dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
    deta = np.abs(eta1 - eta2)
    dR = np.sqrt((eta1 - eta2) ** 2 + dphi ** 2)
    ptmin = np.minimum(pt1, pt2)

    log_Delta = np.log(dR + EPS)
    log_kT = np.log(ptmin * dR + EPS)
    log_z = np.log(ptmin / (pt1 + pt2) + EPS)

    # 4-vectors
    px1, py1, pz1 = pt1 * np.cos(phi1), pt1 * np.sin(phi1), pt1 * np.sinh(eta1)
    px2, py2, pz2 = pt2 * np.cos(phi2), pt2 * np.sin(phi2), pt2 * np.sinh(eta2)
    E1 = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + m1 ** 2)
    E2 = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + m2 ** 2)
    Es, pxs, pys, pzs = E1 + E2, px1 + px2, py1 + py2, pz1 + pz2
    m2_dijet = np.clip(Es ** 2 - pxs ** 2 - pys ** 2 - pzs ** 2, 0.0, None)
    log_m2 = np.log(m2_dijet + EPS)

    dijet_pt = np.sqrt(pxs ** 2 + pys ** 2)
    log_dijet_pt = np.log(dijet_pt + EPS)
    dijet_eta = np.arcsinh(pzs / (dijet_pt + EPS))
    pt_balance = (pt1 - pt2) / (pt1 + pt2)

    pair = np.stack(
        [log_Delta, log_kT, log_z, log_m2, log_dijet_pt,
         dijet_eta, deta, dphi, pt_balance],
        axis=-1,
    )

    node = np.nan_to_num(node, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    pair = np.nan_to_num(pair, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return node, pair


def load_all():
    cache = "features_cache.npz"
    if os.path.exists(cache):
        print(f"[load] using cache {cache}")
        d = np.load(cache, allow_pickle=True)
        return (d["node"], d["pair"], d["labels"],
                d["counts"].item(), int(d["n_min"]))
    node_list, pair_list, lab_list = [], [], []
    counts = {}
    for folder, (label, name) in DATASETS.items():
        print(f"[load] {name}  ({folder})")
        j = read_two_jets(folder, MAX_KEEP_PER_CLASS)
        node, pair = build_features(j)
        counts[name] = node.shape[0]
        print(f"       selected events: {node.shape[0]}")
        node_list.append(node)
        pair_list.append(pair)
        lab_list.append(np.full(node.shape[0], label, dtype=np.int64))

    n_min = min(counts.values())
    print(f"[balance] truncating each class to {n_min} events")
    node_b, pair_b, lab_b = [], [], []
    rng = np.random.RandomState(BASE_SEED)
    for node, pair, lab in zip(node_list, pair_list, lab_list):
        idx = rng.permutation(node.shape[0])[:n_min]
        node_b.append(node[idx]); pair_b.append(pair[idx]); lab_b.append(lab[idx])
    node_out = np.concatenate(node_b); pair_out = np.concatenate(pair_b)
    lab_out = np.concatenate(lab_b)
    np.savez(cache, node=node_out, pair=pair_out, labels=lab_out,
             counts=counts, n_min=n_min)
    return node_out, pair_out, lab_out, counts, n_min


# --------------------------------------------------------------------------
# Step 3 : model
# --------------------------------------------------------------------------
class MiniParT(nn.Module):
    def __init__(self, in_dim, pair_dim=0, use_bias=False):
        super().__init__()
        self.use_bias = use_bias
        self.fc1 = nn.Linear(in_dim, 128)
        if use_bias:
            self.bias_proj = nn.Linear(pair_dim, 128, bias=False)  # no activation
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 3)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.3)

    def forward(self, x, pair=None):
        h = self.fc1(x)
        if self.use_bias:
            h = h + self.bias_proj(pair)     # additive attention bias, pre-GELU
        h = self.drop(self.act(h))
        h = self.drop(self.act(self.fc2(h)))
        h = self.drop(self.act(self.fc3(h)))
        return self.out(h)


VARIANTS = {
    1: dict(use_concat=False, use_bias=False),
    2: dict(use_concat=True,  use_bias=False),
    3: dict(use_concat=False, use_bias=True),
    4: dict(use_concat=True,  use_bias=True),
}


def make_input(node, pair, cfg):
    x = np.concatenate([node, pair], axis=1) if cfg["use_concat"] else node
    return x


# --------------------------------------------------------------------------
# Splits + scaling
# --------------------------------------------------------------------------
def split_and_scale(node, pair, labels, seed):
    """Stratified 70/15/15 split; scalers fit on train only."""
    idx = np.arange(len(labels))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=labels, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=labels[tmp], random_state=seed)

    ns, ps = StandardScaler(), StandardScaler()
    ns.fit(node[tr]); ps.fit(pair[tr])
    node_s = ns.transform(node).astype(np.float32)
    pair_s = ps.transform(pair).astype(np.float32)
    return dict(tr=tr, va=va, te=te), node_s, pair_s


# --------------------------------------------------------------------------
# Train / eval
# --------------------------------------------------------------------------
def train_variant(node_s, pair_s, labels, split, vnum, seed, verbose=False):
    set_seed(seed)
    cfg = VARIANTS[vnum]
    X = make_input(node_s, pair_s, cfg)
    in_dim = X.shape[1]

    dev = torch.device("cpu")
    Xt = torch.tensor(X); Pt = torch.tensor(pair_s); Yt = torch.tensor(labels)

    def loader(idx, shuffle):
        ds = torch.utils.data.TensorDataset(Xt[idx], Pt[idx], Yt[idx])
        return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuffle)

    tl = loader(split["tr"], True)
    vl = loader(split["va"], False)

    model = MiniParT(in_dim, pair_dim=pair_s.shape[1], use_bias=cfg["use_bias"]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit = nn.CrossEntropyLoss()

    best_val, best_state, wait = np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        for xb, pb, yb in tl:
            opt.zero_grad()
            loss = crit(model(xb, pb), yb)
            loss.backward(); opt.step()
        sched.step()

        model.eval()
        vloss, n = 0.0, 0
        with torch.no_grad():
            for xb, pb, yb in vl:
                l = crit(model(xb, pb), yb)
                vloss += l.item() * len(yb); n += len(yb)
        vloss /= n
        if verbose:
            print(f"    V{vnum} seed{seed} ep{ep+1:02d} val_loss={vloss:.4f}")
        if vloss < best_val - 1e-5:
            best_val, best_state, wait = vloss, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def eval_probs(model, node_s, pair_s, vnum, idx):
    cfg = VARIANTS[vnum]
    X = make_input(node_s, pair_s, cfg)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X[idx]), torch.tensor(pair_s[idx]))
        probs = torch.softmax(logits, dim=1).numpy()
    return probs


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_roc(y_true, probs, vnum, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    colors = ["#2166ac", "#b2182b", "#1a9850"]
    aucs = {}
    for c in range(3):
        yb = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(yb, probs[:, c])
        auc = roc_auc_score(yb, probs[:, c])
        aucs[CLASS_NAMES[c]] = auc
        ax.plot(fpr, tpr, color=colors[c], lw=2,
                label=f"{CLASS_NAMES[c]} (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"MiniParT ROC — Variant {vnum}: {VARIANT_DESC[vnum]}")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=140)
    return fig, aucs


def plot_cm(y_true, y_pred, vnum, acc, path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).astype(float)
    cmn = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(CLASS_NAMES); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.1f}%", ha="center", va="center",
                    color="white" if cmn[i, j] > 50 else "black", fontsize=11)
    ax.set_title(f"Confusion Matrix — Variant {vnum}: {VARIANT_DESC[vnum]}\n"
                 f"Test Acc = {acc*100:.2f}%", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=140)
    return fig


# --------------------------------------------------------------------------
# Step 5 : flavor / topology AUCs
# --------------------------------------------------------------------------
def flavor_aucs(y_true, probs):
    # Hbb vs Hcc  (labels 0,1 only), score = P(Hbb)-P(Hcc)
    m = np.isin(y_true, [0, 1])
    score = probs[m, 0] - probs[m, 1]
    hbb_hcc = roc_auc_score((y_true[m] == 0).astype(int), score)
    # signal (0+1) vs QCD(2), score = P0+P1
    sig = (y_true != 2).astype(int)
    sig_qcd = roc_auc_score(sig, probs[:, 0] + probs[:, 1])
    return hbb_hcc, sig_qcd


# --------------------------------------------------------------------------
# Step 4 : ablation
# --------------------------------------------------------------------------
def ablation(model, node_s, pair_s, labels, split, base_acc):
    te = split["te"]
    y = labels[te]
    rows = []
    # pairwise features (indices in pair_s), only affects V2 concat input & bias
    for i, name in enumerate(PAIR_FEATURE_NAMES):
        ps = pair_s.copy(); ps[:, i] = 0.0
        probs = eval_probs(model, node_s, ps, 2, te)
        acc = accuracy_score(y, probs.argmax(1))
        rows.append(("pair:" + name, base_acc, acc, base_acc - acc))
    # node features jet1 (0-9) and jet2 (10-19)
    for jet, off in [("j1", 0), ("j2", 10)]:
        for i, name in enumerate(NODE_FEATURE_NAMES):
            ns = node_s.copy(); ns[:, off + i] = 0.0
            probs = eval_probs(model, ns, pair_s, 2, te)
            acc = accuracy_score(y, probs.argmax(1))
            rows.append((f"node:{jet}:{name}", base_acc, acc, base_acc - acc))
    df = pd.DataFrame(rows, columns=["feature", "baseline_acc", "ablated_acc", "delta_acc"])
    return df.sort_values("delta_acc", ascending=False).reset_index(drop=True)


PHYS_REASON = {
    "pair:log_m2": "dijet invariant mass — peaks at m_H=125 GeV for ttH, falling for QCD",
    "pair:log_Delta": "angular separation ΔR — QCD pairs are wider",
    "pair:log_kT": "relative kT of soft jet — small kT = collinear = signal-like",
    "pair:log_z": "momentum-fraction asymmetry — Higgs decays more symmetric (z≈0.5)",
    "pair:log_dijet_pt": "total dijet pT — boosted-topology handle",
    "pair:dijet_eta": "dijet rapidity — forward vs central production",
    "pair:delta_eta": "eta separation of the two jets",
    "pair:delta_phi": "azimuthal separation (back-to-back vs collinear)",
    "pair:pt_balance": "pT asymmetry of the pair",
    "log_mass": "jet mass — m_b≈4.2 (Hbb), m_c≈1.3 (Hcc), lighter for QCD; top non-tagger var",
    "nConstituents": "particle multiplicity — b-jets fragment into more particles",
    "chHEF": "charged-hadron fraction — shifted by b semileptonic decays",
    "neHEF": "neutral-hadron energy fraction",
    "qgl": "quark-gluon likelihood — separates gluon-initiated QCD jets",
    "puId": "pileup-jet ID — suppresses fake jets",
    "log_pt": "jet transverse momentum",
    "eta": "jet pseudorapidity",
    "phi": "jet azimuth",
    "chEmEF": "charged EM fraction — jet charge/composition proxy",
}


def reason_for(feat):
    if feat.startswith("pair:"):
        return PHYS_REASON.get(feat, "pairwise topology feature")
    core = feat.split(":")[-1]
    return PHYS_REASON.get(core, "node feature")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    set_seed(BASE_SEED)
    node, pair, labels, counts, n_min = load_all()
    print(f"[data] total balanced events: {len(labels)}  (per class {n_min})")

    # ---- baseline seed=42: train all 4 variants ----
    split, node_s, pair_s = split_and_scale(node, pair, labels, BASE_SEED)
    te = split["te"]; y_te = labels[te]

    results = {}   # vnum -> dict
    figs_roc, figs_cm = {}, {}
    for v in [1, 2, 3, 4]:
        print(f"[train] Variant {v} ({VARIANT_DESC[v]}) seed={BASE_SEED}")
        model = train_variant(node_s, pair_s, labels, split, v, BASE_SEED)
        probs = eval_probs(model, node_s, pair_s, v, te)
        preds = probs.argmax(1)
        acc = accuracy_score(y_te, preds)
        hbb_hcc, sig_qcd = flavor_aucs(y_te, probs)
        ovr = roc_auc_score(y_te, probs, multi_class="ovr")
        results[v] = dict(model=model, acc=acc, hbb_hcc=hbb_hcc,
                          sig_qcd=sig_qcd, ovr=ovr, probs=probs)
        print(f"        acc={acc*100:.2f}%  ovrAUC={ovr:.3f}  "
              f"Hbb-Hcc={hbb_hcc:.3f}  sig-QCD={sig_qcd:.3f}")
        fr, _ = plot_roc(y_te, probs, v, f"roc_V{v}.png")
        fc = plot_cm(y_te, preds, v, acc, f"cm_V{v}.png")
        figs_roc[v], figs_cm[v] = fr, fc

    # ---- Step 4 ablation on V2 ----
    print("[ablation] leave-one-out on V2")
    abl = ablation(results[2]["model"], node_s, pair_s, labels, split, results[2]["acc"])

    # ---- Step 6 summary comparison plot ----
    fig_sum = plot_summary(results)

    # ---- Step: seed-to-seed variation for V1 and V2 ----
    print("[seeds] running V1 & V2 across seeds", ALL_SEEDS)
    seed_acc = {1: [], 2: []}
    for s in ALL_SEEDS:
        sp, ns_, ps_ = split_and_scale(node, pair, labels, s)
        for v in [1, 2]:
            if s == BASE_SEED and v in results:
                # reuse baseline train but need same split; retrain for consistency
                pass
            m = train_variant(ns_, ps_, labels, sp, v, s)
            p = eval_probs(m, ns_, ps_, v, sp["te"])
            a = accuracy_score(labels[sp["te"]], p.argmax(1))
            seed_acc[v].append(a)
            print(f"        seed {s} V{v} acc={a*100:.2f}%")

    # ---- Step 7 written conclusions ----
    summary_text = print_conclusions(results, abl, seed_acc)

    # ---- PDF report ----
    build_pdf(results, abl, seed_acc, summary_text,
              figs_roc, figs_cm, fig_sum, y_te, counts, n_min)
    print("\n[done] wrote roc_V{1..4}.png, cm_V{1..4}.png, summary_comparison.png, "
          "MiniParT_report.pdf")


def plot_summary(results):
    vs = [1, 2, 3, 4]
    acc = [results[v]["acc"] for v in vs]
    hh = [results[v]["hbb_hcc"] for v in vs]
    sq = [results[v]["sig_qcd"] for v in vs]
    x = np.arange(len(vs)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, acc, w, label="Test accuracy", color="#4575b4")
    ax.bar(x, hh, w, label="Hbb-vs-Hcc AUC", color="#d73027")
    ax.bar(x + w, sq, w, label="Signal-vs-QCD AUC", color="#1a9850")
    for i, v in enumerate(vs):
        ax.text(i - w, acc[i] + .01, f"{acc[i]:.3f}", ha="center", fontsize=8)
        ax.text(i, hh[i] + .01, f"{hh[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + w, sq[i] + .01, f"{sq[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"V{v}\n{VARIANT_DESC[v]}" for v in vs], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("MiniParT variant comparison")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig("summary_comparison.png", dpi=140)
    return fig


def print_conclusions(results, abl, seed_acc):
    lines = []
    def P(s=""):
        print(s); lines.append(s)

    P("\n" + "=" * 60)
    P("=== RANKED VARIABLE RECOMMENDATIONS ===")
    P("(ranked by ablation Δacc, highest impact first)")
    for i, r in abl.head(12).iterrows():
        P(f"{i+1:2d}. {r['feature']:22s}: Δacc = {r['delta_acc']*100:+5.2f}%  "
          f"| {reason_for(r['feature'])}")

    P("\n=== PAIRWISE FEATURES: YES / NO / UNCERTAIN ===")
    d_acc = (results[2]["acc"] - results[1]["acc"]) * 100
    d_hh = results[2]["hbb_hcc"] - results[1]["hbb_hcc"]
    d_sq = results[2]["sig_qcd"] - results[1]["sig_qcd"]
    best = max(results, key=lambda v: results[v]["acc"])
    verdict = "YES" if d_acc > 0.5 else ("UNCERTAIN" if d_acc > -0.5 else "NO")
    P(f"Conclusion: {verdict}")
    P(f"Overall accuracy gain V1->V2: {d_acc:+.2f} pp")
    P(f"Hbb-vs-Hcc AUC gain V1->V2: {d_hh:+.3f}")
    P(f"Signal-vs-QCD AUC gain V1->V2: {d_sq:+.3f}")
    P(f"Best variant overall: V{best}")

    P("\n=== SEED-TO-SEED VARIATION ===")
    P(f"Seeds tested: {ALL_SEEDS}")
    for v in [1, 2]:
        a = np.array(seed_acc[v]) * 100
        P(f"V{v} accuracy: {a.mean():.2f} ± {a.std():.2f} %")

    P("\n=== MAIN LIMITATIONS ===")
    P("1. No tagger inputs by design: b/c-jet ID relies on kinematics/composition "
      "only, so Hbb-vs-Hcc separation is intrinsically limited.")
    P("2. Two-jet event summary discards the rest of the ttH final state "
      "(leptons, extra jets, MET) and full particle-level substructure a real ParT uses.")
    P("3. Finite balanced sample capped per class; QCD bcToE is one slice of the "
      "full QCD spectrum, so absolute rates need luminosity/cross-section weighting "
      "before physics interpretation.")
    P("=" * 60)
    return "\n".join(lines)


def build_pdf(results, abl, seed_acc, summary_text, figs_roc, figs_cm,
              fig_sum, y_te, counts, n_min):
    with PdfPages("MiniParT_report.pdf") as pdf:
        # title / overview page
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.95, "MiniParT Three-Class Classifier", ha="center",
                 fontsize=18, weight="bold")
        fig.text(0.5, 0.915, "Physics-driven variable study with pairwise interactions",
                 ha="center", fontsize=11, style="italic")
        body = ["Dataset (CMS 2016 UL NanoAODSIM), events passing 2-jet selection:"]
        for name, c in counts.items():
            body.append(f"    {name:22s}: {c:>7d} selected")
        body.append(f"    balanced per class     : {n_min:>7d}")
        body.append("")
        body.append("Model variants:")
        for v in [1, 2, 3, 4]:
            r = results[v]
            body.append(f"    V{v} ({VARIANT_DESC[v]:28s}) "
                        f"acc={r['acc']*100:5.2f}%  ovrAUC={r['ovr']:.3f}  "
                        f"Hbb-Hcc={r['hbb_hcc']:.3f}  sig-QCD={r['sig_qcd']:.3f}")
        fig.text(0.08, 0.86, "\n".join(body), va="top", fontsize=9, family="monospace")
        wrapped = []
        for ln in summary_text.split("\n"):
            wrapped.extend(textwrap.wrap(ln, width=104, subsequent_indent="   ") or [""])
        fig.text(0.06, 0.54, "\n".join(wrapped), va="top", fontsize=6.6, family="monospace")
        pdf.savefig(fig); plt.close(fig)

        # summary comparison
        pdf.savefig(fig_sum)

        # per-variant roc + cm
        for v in [1, 2, 3, 4]:
            pdf.savefig(figs_roc[v])
            pdf.savefig(figs_cm[v])

        # ablation table page
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.5, 0.96, "Feature ablation (leave-one-out on V2, test set)",
                 ha="center", fontsize=13, weight="bold")
        tbl = abl.copy()
        tbl["baseline_acc"] = (tbl["baseline_acc"] * 100).round(2)
        tbl["ablated_acc"] = (tbl["ablated_acc"] * 100).round(2)
        tbl["delta_acc"] = (tbl["delta_acc"] * 100).round(2)
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.86]); ax.axis("off")
        t = ax.table(cellText=tbl.values, colLabels=tbl.columns,
                     loc="center", cellLoc="center")
        t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.3)
        pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()
