# Second dataset: PhysionetMI (written before any score was seen, 2026-12-22)

Question: does CSP+LIF still match CSP+LDA outside BNCI2014_001? The first run had 9 subjects and only a Wilcoxon test (p = 0.49), which cannot show equivalence.

- **Data:** PhysionetMI (eegmmidb), 109 subjects, 64 channels, 1 session, imagined left vs right hand (runs 4, 8, 12), about 45 trials per subject.
- **Pipelines:** CSP+LDA and CSP+LIF from `benchmark.py`, same settings, nothing tuned. The end-to-end LIF is left out of this run because of its cost.
- **Evaluation:** `LeftRightImagery` 8-32 Hz, 64 Hz, `WithinSessionEvaluation`, 5-fold ROC AUC, seed 42.
- **Primary test:** one AUC difference per subject (LIF - LDA). Equivalence by two one-sided t-tests with a margin of ±0.02 AUC, alpha 0.05. Also a bootstrap 95% CI over subjects (10,000 draws) and a Wilcoxon test.
- **Reading, fixed now:** equivalent if both one-sided p < 0.05. If the 95% CI excludes 0 and TOST fails, one pipeline is better. Otherwise inconclusive.
- **Sensitivity:** without subjects 88, 92, 100 and 104, often dropped for timing errors; and only subjects where CSP+LDA has AUC > 0.6, because two pipelines at chance also look equivalent. The second one selects on one of the scores being compared, so it is descriptive only.
- **Check:** the same tests on the 9 subjects of BNCI2014_001 (mean of 2 sessions).
- The result is reported whichever way it goes.
