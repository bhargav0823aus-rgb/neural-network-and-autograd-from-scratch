import numpy as np
import pytest
import torch

from autodiff.draw import to_dot
from autodiff.nn import SGD, Adam, Network
from autodiff.reviews import Averager, pad
from autodiff.tensor import Tensor, cross_entropy

RNG = np.random.default_rng(0)


def nudge(f, x, eps=1e-6):
    """The slow way to get a gradient: change each number a little and see what happens."""
    out = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        keep = x[i]
        x[i] = keep + eps
        up = float(f().data)
        x[i] = keep - eps
        out[i] = (up - float(f().data)) / (2 * eps)
        x[i] = keep
    return out


A, B, C = RNG.normal(size=(3, 4)), RNG.normal(size=(4, 2)), RNG.normal(size=(1, 4))
CASES = {
    "add, copied across rows": lambda a, b, c: (a + c).sum(), "multiply, copied across rows": lambda a, b, c: (a * c * 2.0).sum(),
    "subtract and divide": lambda a, b, c: ((a - 1.0) / (c * c + 1.0)).sum(), "power": lambda a, b, c: (a ** 3).sum(),
    "matrix multiply": lambda a, b, c: ((a @ b) ** 2).sum(), "exp and log": lambda a, b, c: ((a.exp() + 1.0).log()).sum(),
    "tanh": lambda a, b, c: a.tanh().sum(), "relu": lambda a, b, c: a.relu().sum(), "mean of a column": lambda a, b, c: (a.mean(0) ** 2).sum(),
    "sum, keeping the shape": lambda a, b, c: (a * a.sum(1, keepdims=True)).sum(), "reshape and transpose": lambda a, b, c: ((a.reshape(2, 6) @ a.reshape(6, 2)).T ** 2).sum(),
    "rows, one of them twice": lambda a, b, c: (a.rows(np.array([[0, 2], [0, 1]])) ** 2).sum(), "log softmax": lambda a, b, c: (a.log_softmax() * A).sum(),
    "used in two places": lambda a, b, c: (a * a + a).sum(), "cross entropy": lambda a, b, c: cross_entropy(a, np.array([0, 3, 1]))}


@pytest.mark.parametrize("name", CASES)
def test_every_rule_matches_small_nudges(name):
    data = [A.copy(), B.copy(), C.copy()]
    tensors = [Tensor(d) for d in data]
    CASES[name](*tensors).backward()
    for t, d in zip(tensors, data):
        if t.grad is not None:
            assert t.grad == pytest.approx(nudge(lambda: CASES[name](*[Tensor(x) for x in data]), d), abs=1e-5)


def test_a_whole_network_matches_pytorch():
    net, x, y = Network([5, 7, 6, 3], np.random.default_rng(1), "tanh"), RNG.normal(size=(8, 5)).astype(np.float32), RNG.integers(0, 3, 8)
    cross_entropy(net(Tensor(x)), y).backward()
    ws = [torch.tensor(p.data, requires_grad=True) for p in net.parameters()]
    h = torch.tensor(x)
    for i in range(0, 6, 2):
        h = h @ ws[i] + ws[i + 1]
        h = torch.tanh(h) if i < 4 else h
    torch.nn.functional.cross_entropy(h, torch.tensor(y)).backward()
    for p, w in zip(net.parameters(), ws):
        assert np.allclose(p.grad, w.grad.numpy(), atol=1e-6)


def test_adam_matches_pytorch():
    p, q = Tensor(np.array([1.0, -2.0, 3.0])), torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    mine, other = Adam([p], 0.1), torch.optim.Adam([q], 0.1)
    for _ in range(20):
        ((p ** 2) * np.array([1.0, 10.0, 0.1])).sum().backward()
        mine.step()
        other.zero_grad()
        ((q ** 2) * torch.tensor([1.0, 10.0, 0.1])).sum().backward()
        other.step()
    assert np.allclose(p.data, q.detach().numpy(), atol=1e-6)


def test_one_neuron_by_hand():
    w, x, b, y = Tensor(2.0), Tensor(3.0), Tensor(-1.0), Tensor(4.0)
    loss = (w * x + b - y) ** 2
    loss.backward()
    assert (float(loss.data), float(w.grad), float(x.grad), float(b.grad), float(y.grad)) == (1, 6, 4, 2, -2)
    assert "gradient 6" in to_dot(loss)


def test_learns_what_a_straight_line_cannot():
    """Exclusive or: true when exactly one input is on."""
    x, y = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.float32), np.array([0, 1, 1, 0])
    net = Network([2, 8, 2], np.random.default_rng(0), "tanh")
    step = SGD(net.parameters(), 0.5)
    for _ in range(500):
        cross_entropy(net(Tensor(x)), y).backward()
        step.step()
    assert (net(Tensor(x)).data.argmax(1) == y).all()


def test_very_long_histories_do_not_crash():
    t = Tensor(1.0)
    x = t
    for _ in range(5000):
        x = x * 1.0001
    x.backward()
    assert float(t.grad) == pytest.approx(1.0001 ** 5000)


def test_averager_ignores_the_filler():
    m = Averager(10, 4, 5, np.random.default_rng(0))
    assert np.allclose(m(pad([[3, 4]])).data, m(pad([[3, 4], [1, 2, 5, 6]])).data[0], atol=1e-6)
