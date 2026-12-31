# Protocol: does the arbitrary sign of the CSP filters matter?

Written on 2026-12-30, before running anything. Question raised in issue 4.

A CSP filter `w` and `-w` are equally valid, but the LIF encoder only fires on positive input,
so flipping a filter can change the spike counts.

- **Data and split:** same as the published benchmarks. BNCI2014_001 (9 subjects) and PhysionetMI (109), left vs right, 8-32 Hz, 64 Hz, within session, 5-fold (seed 42), AUC, one mean per subject.
- **Check first:** the unmodified pipelines must reproduce the published scores of every subject (difference below 0.001). If not, stop.
- **Sign:** 16 random sign vectors (seeds 0-15), one draw per fold, applied to the same fitted filters.
- **ON/OFF:** two LIF neurons per filter, fed with `+S` and `-S`. Main version adds both counts, so it keeps 8 features. Second version keeps them apart (16 features). Both must give the same AUC when the signs are flipped; if they do not, the code is wrong.

Reading, fixed now, decided on PhysionetMI only:

1. The sign matters for the published conclusion if any of the 16 draws moves the mean AUC by more than 0.01, or makes the 95% CI of LIF - LDA include zero.
2. ON/OFF helps if the paired 95% CI (subjects, bootstrap, 10,000 draws) of ON/OFF sum - original LIF is above zero.
3. ON/OFF closes the gap if it is also equivalent to CSP+LDA (TOST, margin 0.02, p < 0.05).

BNCI2014_001 and the 16-feature version are descriptive. The spread between draws within a subject is reported too.

Not tested: setting `dt = 1 / sfreq`. The encoder is defined in samples on purpose.
