"""Layers and learning rules, built on the engine."""
import numpy as np

from .tensor import Tensor


class Layer:
    def parameters(self):
        out = []
        for v in vars(self).values():
            for item in v if isinstance(v, (list, tuple)) else [v]:
                if isinstance(item, Layer):
                    out += item.parameters()
                elif isinstance(item, Tensor):
                    out.append(item)
        return out


class Linear(Layer):
    def __init__(self, n_in, n_out, rng):
        limit = np.sqrt(6 / (n_in + n_out))  # keeps signals from growing or shrinking as they pass through
        self.w = Tensor(rng.uniform(-limit, limit, (n_in, n_out)).astype(np.float32))
        self.b = Tensor(np.zeros(n_out, np.float32))

    def __call__(self, x):
        return x @ self.w + self.b


class Network(Layer):
    """Linear layers with a bend (relu or tanh) between them. Without the bends it would be one straight line."""

    def __init__(self, sizes, rng, bend="relu"):
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes, sizes[1:])]
        self.bend = bend

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = getattr(x, self.bend)()
        return x


class SGD:
    """Take a step downhill."""

    def __init__(self, parameters, rate):
        self.p, self.rate = parameters, rate

    def step(self):
        for p in self.p:
            p.data -= self.rate * p.grad


class Adam:
    """Like SGD, but every number gets its own step size, based on how large its recent gradients were."""

    def __init__(self, parameters, rate=1e-3, shrink=0.0):
        self.p, self.rate, self.shrink, self.t = parameters, rate, shrink, 0
        self.m, self.v = ([np.zeros_like(p.data) for p in parameters] for _ in range(2))

    def step(self):
        self.t += 1
        for i, p in enumerate(self.p):
            self.m[i] = 0.9 * self.m[i] + 0.1 * p.grad
            self.v[i] = 0.999 * self.v[i] + 0.001 * p.grad ** 2
            step = (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)
            p.data -= (self.rate * (step + self.shrink * p.data)).astype(p.data.dtype)
