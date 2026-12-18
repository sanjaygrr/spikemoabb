"""Run SNN pipelines against classic baselines with MOABB's within-session evaluation.

Usage:
    python benchmark.py --subjects 1 2 3        # quick run
    python benchmark.py                         # all 9 subjects of BNCI2014_001
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

import moabb
from moabb.datasets import BNCI2014_001
from moabb.evaluations import WithinSessionEvaluation
from moabb.paradigms import LeftRightImagery

from spikemoabb import SNNClassifier

RESAMPLE_HZ = 64  # keeps the 8-32 Hz band (Nyquist 32 Hz) and makes the SNN 4x cheaper


def pipelines():
    return {
        "CSP+LDA": make_pipeline(CSP(n_components=8), LDA()),
        "CSP+LIF (SNN)": make_pipeline(SNNClassifier(spatial="csp")),
        "LIF end-to-end (SNN)": make_pipeline(SNNClassifier(spatial="learned", n_filters=16)),
    }


def activity(paradigm, dataset, subjects):
    """Spike counts and operation counts per trial for the SNN pipelines (5-fold, per session)."""
    rows = []
    for subject in subjects:
        X, y, meta = paradigm.get_data(dataset, [subject])
        for session in meta.session.unique():
            m = (meta.session == session).to_numpy()
            Xs, ys = X[m], y[m]
            for name, kw in [("CSP+LIF (SNN)", {"spatial": "csp"}), ("LIF end-to-end (SNN)", {"spatial": "learned", "n_filters": 16})]:
                cv = StratifiedKFold(5, shuffle=True, random_state=42)
                for train, test in cv.split(Xs, ys):
                    clf = SNNClassifier(**kw).fit(Xs[train], ys[train])
                    clf.predict(Xs[test])
                    rows.append({"pipeline": name, "subject": subject, "session": session, **clf.last_stats_})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    moabb.set_log_level("warning")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    dataset = BNCI2014_001()
    if args.subjects:
        dataset.subject_list = args.subjects
    paradigm = LeftRightImagery(resample=RESAMPLE_HZ)

    t0 = time.time()
    evaluation = WithinSessionEvaluation(
        paradigm=paradigm, datasets=[dataset], overwrite=True, random_state=42, hdf5_path=str(out / "moabb")
    )
    scores = evaluation.process(pipelines())
    scores.to_csv(out / "scores.csv", index=False)

    act = activity(paradigm, dataset, dataset.subject_list)
    act.to_csv(out / "activity.csv", index=False)

    summary = scores.groupby("pipeline")["score"].agg(["mean", "std", "count"]).round(3)
    summary["time_s_mean"] = scores.groupby("pipeline")["time"].mean().round(2)
    act_summary = act.drop(columns=["subject", "session"]).groupby("pipeline").mean().round(1)
    print(summary.to_string())
    print(act_summary.to_string())
    (out / "summary.json").write_text(
        json.dumps(
            {
                "dataset": "BNCI2014_001",
                "paradigm": f"LeftRightImagery 8-32 Hz, resample {RESAMPLE_HZ} Hz",
                "evaluation": "WithinSessionEvaluation (5-fold, AUC)",
                "subjects": dataset.subject_list,
                "scores": summary.reset_index().to_dict("records"),
                "activity": act_summary.reset_index().to_dict("records"),
                "wall_time_s": round(time.time() - t0, 1),
                "moabb_version": moabb.__version__,
            },
            indent=2,
            default=float,
        )
    )


if __name__ == "__main__":
    main()
