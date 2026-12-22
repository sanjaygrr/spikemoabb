"""Trials or channels? Follows docs/protocol-why-the-gap.md.

Usage: MOABB_DOWNLOAD_PROVIDER=upstream python why_the_gap.py bnci|physionet [subjects...]
       python why_the_gap.py --summary
"""

import json
import sys
from pathlib import Path

import moabb
import numpy as np
import pandas as pd
import torch
from moabb.datasets import BNCI2014_001, PhysionetMI
from moabb.paradigms import LeftRightImagery
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from benchmark import RESAMPLE_HZ, pipelines

OUT = Path("results_gap")
MOTOR = "Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz".split()
NAMES = {"lda": "CSP+LDA", "lif": "CSP+LIF (SNN)"}


def aucs(X, y):
    pipes, out = pipelines(), {k: [] for k in NAMES}
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
        for k, name in NAMES.items():
            p = clone(pipes[name]).fit(X[train], y[train])
            out[k].append(roc_auc_score(y[test], p.predict_proba(X[test])[:, 1]))
    return {k: np.mean(v) for k, v in out.items()}


def conditions(which, X, y, names, rng):
    if which == "bnci":
        yield "B-full", X, y
        a, b = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        for d in range(10):
            n = (22, 23) if d % 2 else (23, 22)
            i = np.sort(np.r_[rng.choice(a, n[0], replace=False), rng.choice(b, n[1], replace=False)])
            yield "B-few", X[i], y[i]
    else:
        yield "P-full", X, y
        yield "P-motor", X[:, [names.index(c) for c in MOTOR]], y
        for _ in range(5):
            yield "P-random", X[:, np.sort(rng.choice(len(names), 22, replace=False))], y


def run(which, subjects):
    ds = BNCI2014_001() if which == "bnci" else PhysionetMI()
    if which == "physionet":
        ds.feet_runs = []
    paradigm, rows = LeftRightImagery(resample=RESAMPLE_HZ), []
    for s in subjects or ds.subject_list:
        ep, labels, meta = paradigm.get_data(ds, [s], return_epochs=True)
        X, y = ep.get_data(copy=False), (np.asarray(labels) == "right_hand").astype(int)
        for j, ses in enumerate(sorted(meta.session.unique())):
            m = (meta.session == ses).to_numpy()
            for c, Xc, yc in conditions(which, X[m], y[m], ep.ch_names, np.random.default_rng([s, j])):
                rows.append({"condition": c, "subject": s, "session": ses, "trials": len(yc), "channels": Xc.shape[1], **aucs(Xc, yc)})
        print(which, s, flush=True)
    tag = f"_{rows[0]['subject']}" if subjects else ""
    pd.DataFrame(rows).to_csv(OUT / f"{which}{tag}.csv", index=False)


def summary():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*.csv"))])
    g = df.groupby(["condition", "subject", "session"])[["lda", "lif"]].mean().groupby(["condition", "subject"]).mean()
    delta = (g.lif - g.lda).unstack(0)
    boot = lambda d: np.percentile(np.random.default_rng(0).choice(d, (10_000, len(d))).mean(1), [2.5, 97.5]).tolist()
    res = {"conditions": {}, "contrasts": {}}
    for c in delta:
        d = delta[c].dropna().to_numpy()
        res["conditions"][c] = {"n": len(d), "lda": g.lda[c].mean(), "lif": g.lif[c].mean(), "delta": d.mean(), "ci95": boot(d)}
    for name, a, b in (("trials", "B-few", "B-full"), ("channels, motor", "P-motor", "P-full"), ("channels, random", "P-random", "P-full")):
        d = (delta[a] - delta[b]).dropna().to_numpy()
        res["contrasts"][name] = {"n": len(d), "change": d.mean(), "ci95": boot(d)}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    moabb.set_log_level("warning")
    if sys.argv[1] == "--summary":
        summary()
    else:
        run(sys.argv[1], [int(a) for a in sys.argv[2:]])
