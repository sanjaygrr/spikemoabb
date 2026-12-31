"""Does the arbitrary sign of CSP filters change CSP+LIF? Follows docs/protocol-csp-sign.md."""

import json
import sys
from pathlib import Path

import moabb
import numpy as np
import pandas as pd
import torch
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001, PhysionetMI
from moabb.paradigms import LeftRightImagery
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from benchmark import RESAMPLE_HZ
from spikemoabb import SNNClassifier

DRAWS = 16


def counts(clf, X, sign=1.0):
    """Spike counts per trial and filter, with every filter multiplied by its sign."""
    with torch.no_grad():
        z, _ = clf.lif_(clf._current(X) * torch.as_tensor(sign, dtype=torch.float32))
    return z.sum(0).numpy()


def fold_scores(Xtr, ytr, Xte, yte, fold):
    def auc(ftr, fte):
        return roc_auc_score(yte, LDA().fit(ftr, ytr).decision_function(fte))

    out = {"lda": roc_auc_score(yte, make_pipeline(CSP(n_components=8), LDA()).fit(Xtr, ytr).decision_function(Xte))}
    clf = SNNClassifier(spatial="csp").fit(Xtr, ytr)
    out["lif"] = roc_auc_score(yte, clf.predict_proba(Xte)[:, 1])
    tr, te = [[counts(clf, X, s) for s in (1.0, -1.0)] for X in (Xtr, Xte)]
    pick = lambda c, s: np.where(s > 0, c[0], c[1])
    for d in range(-1, DRAWS):
        s = np.ones(8) if d < 0 else np.random.default_rng([d, fold]).choice([-1, 1], 8)
        a, b = [(pick(c, s), pick(c, -s)) for c in (tr, te)]
        tag = "" if d < 0 else f"_{d}"
        if d >= 0:
            out[f"sign{tag}"] = auc(np.log1p(a[0]), np.log1p(b[0]))
        out[f"sum{tag}"] = auc(np.log1p(a[0] + a[1]), np.log1p(b[0] + b[1]))
        out[f"apart{tag}"] = auc(np.log1p(np.hstack(a)), np.log1p(np.hstack(b)))
    return out


def run(name):
    ds = BNCI2014_001() if name == "bnci" else PhysionetMI()
    if name == "physionet":
        ds.feet_runs = []
    par, rows = LeftRightImagery(resample=RESAMPLE_HZ), []
    for subject in ds.subject_list:
        X, y, meta = par.get_data(ds, [subject])
        y = (y == "right_hand").astype(int)
        for session in meta.session.unique():
            m = (meta.session == session).to_numpy()
            Xs, ys = X[m], y[m]
            for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(Xs, ys)):
                rows.append({"subject": subject, **fold_scores(Xs[tr], ys[tr], Xs[te], ys[te], k)})
        print(name, subject, flush=True)
    return pd.DataFrame(rows).groupby("subject").mean()


def paired(d):
    d = np.asarray(d)
    boot = np.random.default_rng(0).choice(d, (10_000, len(d))).mean(1)
    p = max(stats.ttest_1samp(d, -0.02, alternative="greater").pvalue, stats.ttest_1samp(d, 0.02, alternative="less").pvalue)
    return {"diff": d.mean(), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "p_tost": p}


def summary(t, published):
    old = pd.read_csv(published).groupby(["subject", "pipeline"])["score"].mean().unstack()
    signs = t[[f"sign_{d}" for d in range(DRAWS)]]
    draws = [paired(t[c] - t.lda) for c in signs]
    return {
        "n": len(t),
        "max_diff_published": {"lda": (t.lda - old["CSP+LDA"]).abs().max(), "lif": (t.lif - old["CSP+LIF (SNN)"]).abs().max()},
        "max_diff_invariance": max((t[f"{v}_{d}"] - t[v]).abs().max() for v in ("sum", "apart") for d in range(DRAWS)),
        "auc": t[["lda", "lif", "sum", "apart"]].mean().to_dict(),
        "sign_mean_auc_min_max": [signs.mean().min(), signs.mean().max()],
        "sign_sd_within_subject": signs.std(axis=1).mean(),
        "sign_range_within_subject": (signs.max(axis=1) - signs.min(axis=1)).mean(),
        "draws_where_ci_includes_zero": sum(d["ci95"][0] <= 0 <= d["ci95"][1] for d in draws),
        "sum - lif": paired(t["sum"] - t.lif), "apart - lif": paired(t.apart - t.lif),
        "lif - lda": paired(t.lif - t.lda), "sum - lda": paired(t["sum"] - t.lda), "apart - lda": paired(t.apart - t.lda),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    moabb.set_log_level("warning")
    out = Path("results_sign")
    out.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["bnci", "physionet"]:
        t = run(name)
        t.to_csv(out / f"{name}.csv")
        res = summary(t, "results/scores.csv" if name == "bnci" else "results_physionet/scores.csv")
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float), flush=True)
