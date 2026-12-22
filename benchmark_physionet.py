"""CSP+LDA vs CSP+LIF on PhysionetMI, following docs/protocol-physionet.md.

Usage: MOABB_DOWNLOAD_PROVIDER=upstream python benchmark_physionet.py [--subjects 1 2]
       python benchmark_physionet.py --merge DIR1 DIR2   (join runs over different subjects)
"""

import argparse
import json
from pathlib import Path

import moabb
import numpy as np
import pandas as pd
import torch
from moabb.datasets import PhysionetMI
from moabb.evaluations import WithinSessionEvaluation
from moabb.paradigms import LeftRightImagery
from scipy import stats

from benchmark import RESAMPLE_HZ, pipelines

MARGIN = 0.02
A, B = "CSP+LDA", "CSP+LIF (SNN)"


def compare(scores):
    """One row per subject; TOST, bootstrap CI and Wilcoxon on LIF - LDA."""
    t = scores.groupby(["subject", "pipeline"])["score"].mean().unstack()
    d = (t[B] - t[A]).to_numpy()
    boot = np.random.default_rng(0).choice(d, (10_000, len(d))).mean(1)
    p_low = stats.ttest_1samp(d, -MARGIN, alternative="greater").pvalue
    p_high = stats.ttest_1samp(d, MARGIN, alternative="less").pvalue
    return {
        "n": len(d), "auc_lda": t[A].mean(), "auc_lif": t[B].mean(), "diff": d.mean(), "sd": d.std(ddof=1),
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "p_tost": max(p_low, p_high),
        "p_wilcoxon": stats.wilcoxon(d).pvalue, "lif_better": int((d > 0).sum()), "lda_better": int((d < 0).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--out", default="results_physionet")
    ap.add_argument("--merge", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(1)
    moabb.set_log_level("warning")
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    if args.merge:
        scores = pd.concat([pd.read_csv(Path(d) / "scores.csv") for d in args.merge]).sort_values(["subject", "pipeline"])
        assert not scores.duplicated(["subject", "pipeline"]).any()
    else:
        ds = PhysionetMI(subjects=args.subjects) if args.subjects else PhysionetMI()
        ds.feet_runs = []  # not used by left vs right; halves the download
        ev = WithinSessionEvaluation(
            paradigm=LeftRightImagery(resample=RESAMPLE_HZ), datasets=[ds], overwrite=True, random_state=42, hdf5_path=str(out / "moabb")
        )
        scores = ev.process({k: v for k, v in pipelines().items() if k in (A, B)})
        scores["subject"] = scores["subject"].astype(int)
    scores.to_csv(out / "scores.csv", index=False)

    good = scores[scores.pipeline == A].groupby("subject")["score"].mean()
    good = good[good > 0.6].index
    res = {
        "margin": MARGIN,
        "all": compare(scores),
        "without 88, 92, 100, 104": compare(scores[~scores.subject.isin([88, 92, 100, 104])]),
        "LDA above 0.6 (descriptive)": compare(scores[scores.subject.isin(good)]) if len(good) > 1 else None,
        "BNCI2014_001": compare(pd.read_csv("results/scores.csv")),
    }
    (out / "equivalence.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
