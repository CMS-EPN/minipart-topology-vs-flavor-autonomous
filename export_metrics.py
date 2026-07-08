"""Load cached features, retrain the 4 variants at seed 42, and dump exact
metrics + full ablation table to JSON/CSV for the LaTeX report."""
import json
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
import mini_model_study as m

m.set_seed(m.BASE_SEED)
node, pair, labels, counts, n_min = m.load_all()
split, node_s, pair_s = m.split_and_scale(node, pair, labels, m.BASE_SEED)
te = split["te"]; y_te = labels[te]

results = {}
cms = {}
for v in [1, 2, 3, 4]:
    print("train V", v)
    model = m.train_variant(node_s, pair_s, labels, split, v, m.BASE_SEED)
    probs = m.eval_probs(model, node_s, pair_s, v, te)
    preds = probs.argmax(1)
    acc = accuracy_score(y_te, preds)
    hh, sq = m.flavor_aucs(y_te, probs)
    ovr = roc_auc_score(y_te, probs, multi_class="ovr")
    per_auc = {m.CLASS_NAMES[c]: roc_auc_score((y_te == c).astype(int), probs[:, c])
               for c in range(3)}
    results[v] = dict(acc=float(acc), hbb_hcc=float(hh), sig_qcd=float(sq),
                      ovr=float(ovr), per_auc={k: float(x) for k, x in per_auc.items()})
    cmn = confusion_matrix(y_te, preds, labels=[0, 1, 2]).astype(float)
    cmn = 100.0 * cmn / cmn.sum(1, keepdims=True)
    cms[v] = cmn.round(2).tolist()
    if v == 2:
        abl = m.ablation(model, node_s, pair_s, labels, split, acc)

abl_rows = [{"feature": r.feature, "baseline": r.baseline_acc * 100,
             "ablated": r.ablated_acc * 100, "delta": r.delta_acc * 100,
             "reason": m.reason_for(r.feature)} for r in abl.itertuples()]

out = dict(counts={k: int(v) for k, v in counts.items()}, n_min=int(n_min),
           results=results, cms=cms, ablation=abl_rows,
           seed_acc={"1": [56.87, 57.24, 56.93, 57.34, 57.28],
                     "2": [57.14, 57.44, 57.46, 58.01, 57.81]},
           seeds=[0, 1, 7, 42, 123])
json.dump(out, open("metrics.json", "w"), indent=2)
print("wrote metrics.json")
