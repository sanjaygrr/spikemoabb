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

- **CSP+LIF matches CSP+LDA.** The paired difference across the 18 sessions is −0.001 ± 0.027, and a Wilcoxon signed-rank test gives p = 0.49. Here the log-variance step is replaced by LIF neurons, so the readout sees only about 230 binary events per 4-second trial.
- **The end-to-end SNN is clearly worse** with 72 training trials per fold. It overfits, and in early tests its neurons went silent until a firing-rate penalty was added.
- Both pipelines still apply a dense spatial filter (45k–90k MACs per trial). Only the step after it is event driven. The SynOps figures come from counting, not from measuring on hardware.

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
pytest
```

Norse currently needs `torch<2.16` because torch 2.16 removed `torch.jit.script`.

## Next

- More datasets and paradigms (4-class MI, P300, SSVEP) through MOABB's cross-session evaluation.
- Delta-modulation input encoding, so the spatial filter is event driven as well.
- Export to [NIR](https://github.com/neuromorphs/NIR) so trained networks can run on neuromorphic hardware.
- Report NeuroBench metrics directly.

## License

BSD-3-Clause, the same as MOABB.
