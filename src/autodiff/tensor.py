"""Automatic differentiation: write ordinary maths, get every gradient for free.

Each operation remembers two things: which tensors it was made from, and how to pass a gradient back to them.
Calling backward() on the final number walks through that history in reverse. Each step is one small rule that you
could work out by hand. The chain rule joins them together.
"""
import numpy as np


def fit(g, shape):
    """Undo broadcasting. If one number was copied across a row, its gradient is the sum over that row."""
    while g.ndim > len(shape):
        g = g.sum(0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, parents=(), op="", back=None, name=""):
        self.data = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=np.float64)
        self.parents, self.op, self.back, self.name, self.grad = parents, op, back, name, None

    shape = property(lambda self: self.data.shape)

    # ---- the rules: each operation says how to pass the gradient g back to what it was made from ----
    def __add__(self, other):
        other = wrap(other)
        return Tensor(self.data + other.data, (self, other), "+", lambda g: (g, g))

    def __mul__(self, other):
        other = wrap(other)
        return Tensor(self.data * other.data, (self, other), "×", lambda g: (g * other.data, g * self.data))

    def __pow__(self, n):
        return Tensor(self.data ** n, (self,), f"power {n}", lambda g: (g * n * self.data ** (n - 1),))

    def __matmul__(self, other):
        return Tensor(self.data @ other.data, (self, other), "@",
                      lambda g: (g @ np.swapaxes(other.data, -1, -2), np.swapaxes(self.data, -1, -2) @ g))

    def exp(self):
        out = np.exp(self.data)
        return Tensor(out, (self,), "exp", lambda g: (g * out,))

    def log(self):
        return Tensor(np.log(self.data), (self,), "log", lambda g: (g / self.data,))

    def tanh(self):
        out = np.tanh(self.data)
        return Tensor(out, (self,), "tanh", lambda g: (g * (1 - out ** 2),))

    def relu(self):
        on = self.data > 0
        return Tensor(self.data * on, (self,), "relu", lambda g: (g * on,))

    def sum(self, axis=None, keepdims=False):
        def back(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return (np.broadcast_to(g, self.shape),)
        return Tensor(np.asarray(self.data.sum(axis=axis, keepdims=keepdims)), (self,), "sum", back)

    def reshape(self, *shape):
        return Tensor(self.data.reshape(*shape), (self,), "reshape", lambda g: (g.reshape(self.shape),))

    @property
    def T(self):
        return Tensor(np.swapaxes(self.data, -1, -2), (self,), "transpose", lambda g: (np.swapaxes(g, -1, -2),))

    def rows(self, ids):
        """Pick rows by number, as a word embedding does. A row picked twice gets both gradients, added up."""
        def back(g):
            out = np.zeros_like(self.data)
            np.add.at(out, ids.ravel(), g.reshape(-1, self.shape[-1]))
            return (out,)
        return Tensor(self.data[ids], (self,), "rows", back)

    def log_softmax(self):
        """Turn scores into log probabilities. Done in one step, because exp then log can run out of digits."""
        top = self.data - self.data.max(-1, keepdims=True)
        out = top - np.log(np.exp(top).sum(-1, keepdims=True))
        return Tensor(out, (self,), "log softmax", lambda g: (g - np.exp(out) * g.sum(-1, keepdims=True),))

    # ---- built from the rules above, so they need no rules of their own ----
    __radd__, __rmul__ = __add__, __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + -wrap(other)

    def __rsub__(self, other):
        return wrap(other) + -self

    def __truediv__(self, other):
        return self * wrap(other) ** -1

    def mean(self, axis=None, keepdims=False):
        out = self.sum(axis, keepdims)
        return out * (out.data.size / self.data.size)

    # ---- the engine ----
    def history(self):
        """Every tensor that led to this one, with parents always before children."""
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            t, ready = stack.pop()
            if ready:
                order.append(t)
            elif id(t) not in seen:
                seen.add(id(t))
                stack.append((t, True))
                stack.extend((p, False) for p in t.parents)
        return order

    def backward(self):
        """Fill in .grad for everything that led here: how much would this number change if that one changed a little?"""
        order = self.history()
        for t in order:
            t.grad = None
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t.back:
                for parent, g in zip(t.parents, t.back(t.grad)):
                    g = fit(g, parent.shape)
                    parent.grad = g if parent.grad is None else parent.grad + g  # used twice? add both gradients
        return self


def wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def cross_entropy(scores, answers):
    """The average of -log(probability given to the right answer)."""
    n = len(answers)
    picked = np.zeros(scores.shape, scores.data.dtype)
    picked[np.arange(n), answers] = 1 / n
    return -(scores.log_softmax() * picked).sum()
