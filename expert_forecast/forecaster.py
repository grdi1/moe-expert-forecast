"""The trained forecaster in plain NumPy: feed it windows, ask it for forecasts.

    logit[p, r] = MLP(features of pair p)[r]  +  <U_r c, E_p>  +  b[p, r]

c is the model's current hidden state, E_p a learned vector per pair and U_r a learned projection per range, so the
second term says how well the current text fits the expert. The MLP reads the pair's history, these four scores and
the shared inputs; its first layer is rescaled by the hidden state (FiLM).

The engine runs the same computation in CUDA. This version is the readable reference; net.py has the trainable one.
"""
import numpy as np

from .history import ContextHistory, PairHistory, ema_step
from .modelfile import read_model
from .ranges import RANGE_LEN


def _relu(x):
    return np.maximum(x, 0.0, out=x)


class Forecaster:
    def __init__(self, model):
        self.model = model
        self.w = {k: np.asarray(v, np.float32) for k, v in model.tensors.items()}
        half_lives = np.clip(np.exp(self.w["theta"]), *model.half_life_range)          # [n_layers, 5]
        alpha = np.repeat(ema_step(half_lives).astype(np.float32), model.n_expert, axis=0)
        self.pairs = PairHistory(alpha, self.w["rank_log"])
        self.context = ContextHistory(model.ctx_dim, model.topic_half_lives)

    @classmethod
    def load(cls, path):
        return cls(read_model(path))

    def update(self, window):
        """Take in the window that just finished."""
        self.pairs.update(window.used, window.counts, window.rows)
        self.context.update(window.hidden, window.new_request)

    def logits(self):
        w, c = self.w, self.context.context
        directions = np.einsum("c,rcd->rd", c, w["U"], optimize=True)                  # [4, embed_dim]
        scores = w["E"] @ directions.T                                                 # [n_pairs, 4]
        shared = np.broadcast_to(self.context.features(), (len(scores), len(self.context.steps) + 2))
        x = np.concatenate([self.pairs.features(), scores, shared], axis=1)
        gate = w["film_c2.weight"] @ _relu(w["film_c1.weight"] @ c + w["film_c1.bias"]) + w["film_c2.bias"]
        scale, shift = np.split(gate, 2)
        x = _relu((1.0 + scale) * (x @ w["mlp.0.weight"].T + w["mlp.0.bias"]) + shift)
        x = _relu(x @ w["mlp.2.weight"].T + w["mlp.2.bias"])
        return x @ w["mlp.4.weight"].T + w["mlp.4.bias"] + scores + w["b"]

    def forecast(self):
        """Expected number of windows using each pair, [n_pairs, 4]."""
        return np.asarray(RANGE_LEN, np.float32) / (1.0 + np.exp(-self.logits()))
