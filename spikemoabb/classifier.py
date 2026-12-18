"""Spiking neural network classifiers for EEG with a scikit-learn API.

They take the arrays MOABB paradigms produce, shape (n_trials, n_channels, n_times),
so they drop into any MOABB pipeline next to CSP+LDA, Riemannian methods, etc.

Two variants:

* ``spatial="csp"``: CSP spatial filters -> LIF neurons -> spike counts -> LDA.
  A LIF neuron with short time constants fires on the positive peaks of its input,
  so its spike count tracks the amplitude of the filtered rhythm. It replaces the
  log-variance step of CSP+LDA with an event-driven encoder; only spikes reach the
  readout.
* ``spatial="learned"``: Linear spatial filter -> LIF -> Linear -> leaky integrator,
  trained end to end with surrogate gradients (Norse) and a firing-rate penalty that
  keeps neurons from going silent.

Time is measured in samples: one simulation step of dt = 1 ms per EEG sample.
"""

from __future__ import annotations

import numpy as np
import torch
from mne.decoding import CSP
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder

from norse.torch import LI, LIF, LIFParameters

# synaptic current follows the input within one step; membrane averages ~2 steps
FAST_LIF = LIFParameters(tau_syn_inv=torch.tensor(1000.0), tau_mem_inv=torch.tensor(500.0))


class _SNN(torch.nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_classes: int):
        super().__init__()
        self.fc_in = torch.nn.Linear(n_in, n_hidden)
        self.lif = LIF(FAST_LIF)
        self.fc_out = torch.nn.Linear(n_hidden, n_classes)
        self.li = LI()

    def forward(self, x: torch.Tensor):
        # x: (T, B, n_in)
        z, _ = self.lif(self.fc_in(x))  # hidden spikes (T, B, H)
        v, _ = self.li(self.fc_out(z))  # readout voltage (T, B, C)
        return v.mean(0), z


class SNNClassifier(ClassifierMixin, BaseEstimator):
    """Leaky integrate-and-fire classifier for EEG epochs.

    Parameters
    ----------
    spatial : "csp" (fixed CSP filters, LDA on spike counts) or "learned" (end to end).
    n_filters : CSP filters (csp) or LIF neurons (learned).
    input_gain : scale of the input current, in units of the training std of each input.
    target_rate : firing rate the penalty pulls towards (learned only).
    """

    def __init__(
        self,
        spatial: str = "csp",
        n_filters: int = 8,
        input_gain: float = 2.0,
        epochs: int = 60,
        lr: float = 5e-3,
        batch_size: int = 16,
        target_rate: float = 0.05,
        random_state: int = 42,
    ):
        self.spatial = spatial
        self.n_filters = n_filters
        self.input_gain = input_gain
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.target_rate = target_rate
        self.random_state = random_state

    # -- shared ------------------------------------------------------------
    def _current(self, X: np.ndarray) -> torch.Tensor:
        """Project to the spatial inputs, scale, return (T, B, n_inputs) float32."""
        X = np.asarray(X, dtype=np.float32)
        if self.spatial == "csp":
            X = np.einsum("fc,nct->nft", self.filters_, X)
        A = X / self.scale_[None, :, None] * self.input_gain
        return torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32)).permute(2, 0, 1)

    @torch.no_grad()
    def _encode(self, X):
        """CSP variant: spike trains of the LIF encoder, (T, B, n_filters)."""
        z, _ = self.lif_(self._current(X))
        return z

    @staticmethod
    def _features(z: torch.Tensor) -> np.ndarray:
        return np.log1p(z.sum(0).numpy())

    # -- sklearn API -------------------------------------------------------
    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        y_idx = self.le_.transform(y)
        X = np.asarray(X, dtype=np.float32)

        if self.spatial == "csp":
            csp = CSP(n_components=self.n_filters).fit(X.astype(np.float64), y)
            self.filters_ = csp.filters_[: self.n_filters].astype(np.float32)
            S = np.einsum("fc,nct->nft", self.filters_, X)
            self.scale_ = S.std(axis=(0, 2)) + 1e-8
            self.lif_ = LIF(FAST_LIF)
            self.readout_ = LinearDiscriminantAnalysis().fit(self._features(self._encode(X)), y_idx)
        elif self.spatial == "learned":
            self.scale_ = X.std(axis=(0, 2)) + 1e-8
            self._fit_learned(self._current(X), torch.as_tensor(y_idx, dtype=torch.long))
        else:
            raise ValueError(f"unknown spatial {self.spatial!r}")
        return self

    def _fit_learned(self, data, y_idx):
        rng = np.random.default_rng(self.random_state)
        self.net_ = _SNN(data.shape[2], self.n_filters, len(self.classes_))
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        n = data.shape[1]
        self.net_.train()
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = torch.as_tensor(order[start : start + self.batch_size])
                logits, z = self.net_(data[:, idx])
                loss = torch.nn.functional.cross_entropy(logits, y_idx[idx])
                loss = loss + (z.mean() - self.target_rate) ** 2
                opt.zero_grad()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def _scores(self, X):
        if self.spatial == "csp":
            z = self._encode(X)
            proba = self.readout_.predict_proba(self._features(z))
        else:
            self.net_.eval()
            logits, z = self.net_(self._current(X))
            proba = torch.softmax(logits, dim=1).numpy()
        self.last_stats_ = self._activity_stats(z)
        return proba

    def predict_proba(self, X):
        return self._scores(X)

    def predict(self, X):
        return self.classes_[self._scores(X).argmax(1)]

    def _activity_stats(self, z: torch.Tensor) -> dict:
        """Per-trial activity, the quantities NeuroBench uses for energy estimates."""
        n_steps, n_trials, n_hidden = z.shape
        n_classes = len(self.classes_)
        n_channels = self.filters_.shape[1] if self.spatial == "csp" else self.net_.fc_in.in_features
        spikes = z.sum().item() / n_trials
        return {
            "spikes_per_trial": spikes,
            "firing_rate": spikes / (n_hidden * n_steps),
            # dense spatial filter: one multiply-accumulate per channel, neuron and step
            "spatial_macs_per_trial": n_steps * n_channels * n_hidden,
            # event driven readout: each spike costs one accumulate per output it reaches
            "readout_synops_per_trial": spikes * n_classes,
        }
