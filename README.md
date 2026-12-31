# spikemoabb

Spiking neural network (SNN) pipelines for [MOABB](https://github.com/NeuroTechX/moabb), the standard benchmark for EEG brain-computer interfaces.

MOABB compares CSP, Riemannian and deep learning pipelines across dozens of datasets, but it has no spiking pipelines. Most SNN-for-BCI papers report results on their own splits, so the numbers can't be compared. `spikemoabb` provides scikit-learn classifiers built with [Norse](https://github.com/norse/norse) that plug into any MOABB evaluation, and it also reports spike counts so energy estimates can be made the [NeuroBench](https://github.com/NeuroBench/neurobench) way.

## First result

BNCI2014_001 (BCI Competition IV 2a), left vs right hand motor imagery, 9 subjects × 2 sessions, MOABB `WithinSessionEvaluation` (5-fold ROC AUC), 8–32 Hz, resampled to 64 Hz.

| Pipeline | AUC (mean ± sd) | Spikes per trial | Readout ops per trial |
|---|---|---|---|
| CSP+LDA (baseline) | 0.837 ± 0.161 | — | — |
| **CSP+LIF (SNN)** | **0.836 ± 0.153** | 231 | 462 SynOps |
| LIF end-to-end (SNN) | 0.749 ± 0.187 | 350 | 700 SynOps |

![results](results/results.png)

- **CSP+LIF matches CSP+LDA on these 9 subjects.** It did not hold on a larger dataset, see below. The paired difference across the 18 sessions is −0.001 ± 0.027, and a Wilcoxon signed-rank test gives p = 0.49. Here the log-variance step is replaced by LIF neurons, so the readout sees only about 230 binary events per 4-second trial.
- **The end-to-end SNN is clearly worse** with 72 training trials per fold. It overfits, and in early tests its neurons went silent until a firing-rate penalty was added.
- Both pipelines still apply a dense spatial filter (45k–90k MACs per trial). Only the step after it is event driven. The SynOps figures come from counting, not from measuring on hardware.

## Second result: 109 people, and the tie breaks

PhysionetMI, left vs right hand motor imagery, 109 subjects, 1 session of about 45 trials, same settings, nothing tuned. The test and how to read it were [written down before any score was seen](docs/protocol-physionet.md).

| Subjects | CSP+LDA | CSP+LIF | Difference (95% CI) | Equivalent within ±0.02? |
|---|---|---|---|---|
| **PhysionetMI, all 109** | **0.647** | **0.620** | **−0.027 (−0.046 to −0.008)** | **No (TOST p = 0.76)** |
| PhysionetMI, without 88, 92, 100, 104 | 0.650 | 0.618 | −0.032 (−0.050 to −0.014) | No (p = 0.89) |
| BNCI2014_001, 9 | 0.837 | 0.836 | −0.001 (−0.011 to 0.009) | Yes, but post hoc (p = 0.001) |

- **The ±0.02 margin was planned for PhysionetMI only.** It was written down after the BNCI2014_001 scores were known, so the match on those 9 subjects is post hoc.
- The BNCI2014_001 interval is a t interval, because a percentile bootstrap is too narrow with 9 subjects (it gave −0.009 to 0.007). The other two rows are bootstrap intervals. The interval that goes with the TOST is the 90% one, −0.009 to 0.007 with the t distribution.
- **CSP+LIF is worse here.** The interval excludes zero (Wilcoxon p = 0.008). LDA wins in 60 subjects, LIF in 42, and 7 tie.
- **Part of that gap depends on an arbitrary sign.** CSP filters can be flipped without changing LDA, but LIF neurons only fire on one side. Over 16 random sign choices the mean LIF AUC goes from 0.616 to 0.633, below LDA (0.647) every time, though in 4 of them the interval includes zero. Summing ON and OFF neurons removes the dependence, but the gain over the original LIF is not conclusive: +0.009 (95% CI −0.001 to 0.020). Protocol in `docs/protocol-csp-sign.md`, script in `csp_sign.py`. Thanks to @neowalter for pointing it out in #4.
- **The gap is wider where there is something to decode:** −0.056 in the 54 subjects where CSP+LDA passes 0.6. That group is picked using one of the two scores, which favours LDA, so take it as a description only.
Scores are in `results_physionet/`.

### Why does it lose? Few trials is the best lead so far

PhysionetMI has fewer trials per session (about 45 against 144) and more channels (64 against 22). [`why_the_gap.py`](why_the_gap.py) changes one at a time, inside each dataset ([protocol](docs/protocol-why-the-gap.md), written first).

| Condition | CSP+LDA | CSP+LIF | LIF − LDA |
|---|---|---|---|
| BNCI2014_001, 144 trials | 0.837 | 0.836 | −0.001 |
| BNCI2014_001, cut to 45 trials | 0.784 | 0.769 | −0.015 |
| PhysionetMI, 64 channels | 0.647 | 0.620 | −0.027 |
| PhysionetMI, the 22 channels of BNCI2014_001 | 0.647 | 0.634 | −0.013 |
| PhysionetMI, 22 random channels | 0.648 | 0.622 | −0.025 |

- **Fewer trials open the gap:** −0.014 (95% CI −0.025 to −0.004). This rests on 9 people, with the gap widening in 6 of them. An exact sign-flip test, added after seeing the result, gives p = 0.051, so treat it as suggestive.
- **Channels: not shown.** Keeping only the motor channels changes the gap by +0.014, but the interval includes zero (−0.006 to 0.035). With 22 random channels it does not move (+0.001, −0.016 to 0.018).
- The trials effect was measured on BNCI2014_001 only. It is compatible with few trials costing LIF on PhysionetMI, but it does not prove that this is the cause there.

## How it works

```
EEG (22 ch) ──CSP filters──▶ 8 LIF neurons ──spike counts──▶ LDA
```

A LIF neuron with short time constants fires on the positive peaks of its input current. Its spike count therefore tracks the amplitude of the filtered mu/beta rhythm, which is what CSP's log-variance feature measures.

## Use

```python
from sklearn.pipeline import make_pipeline
from spikemoabb import SNNClassifier

pipelines = {"CSP+LIF": make_pipeline(SNNClassifier(spatial="csp"))}
# pass to any moabb.evaluations.*Evaluation
```

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
python benchmark.py --subjects 1 2 3   # quick
python benchmark.py                    # all 9 subjects, ~30 min on a laptop CPU
python plot.py
MOABB_DOWNLOAD_PROVIDER=upstream python benchmark_physionet.py   # 109 subjects
pytest
```

Norse currently needs `torch<2.16` because torch 2.16 removed `torch.jit.script`.

## Next

- Make the spike-count readout need fewer trials, for example with shrinkage LDA, and test it on held-out data.
- More datasets and paradigms (4-class MI, P300, SSVEP) through MOABB's cross-session evaluation.
- Delta-modulation input encoding, so the spatial filter is event driven as well.
- Export to [NIR](https://github.com/neuromorphs/NIR) so trained networks can run on neuromorphic hardware.
- Report NeuroBench metrics directly.

## License

BSD-3-Clause, the same as MOABB.
