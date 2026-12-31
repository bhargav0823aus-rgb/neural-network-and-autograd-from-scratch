# Neural Network and Autograd From Scratch

Every neural network learns the same way. Work out how wrong it is, then nudge its numbers in the direction that makes it less wrong. A network can have millions of numbers, so who works out all those directions?

Libraries such as PyTorch do it automatically. This project shows how, by building a small version from scratch in NumPy: an engine that takes ordinary maths and works out **every gradient by itself**. Then it uses that engine to train a real text classifier.

## Why this matters

Everything that is called deep learning rests on this one trick. PyTorch, TensorFlow and JAX are, at heart, engines that keep a record of a calculation and then walk through it backwards. The same method is used outside of language as well, for example in weather forecasting and in designing aircraft parts.

There are three ways to find the direction for every number, and it helps to see why only one of them works for large networks:

| Way | How | Problem |
|---|---|---|
| By hand | write down a formula for each number | slow, easy to get wrong, and useless as soon as you change the network |
| By nudging | change one number a little, run everything again, and see what happens | needs one full run *for each number* |
| **By walking backwards** | run once forwards and once backwards | none of these |

On my laptop, a small network with 4,290 numbers needs 0.24 milliseconds to calculate its answer. Going forwards and backwards takes 0.80 milliseconds, and then **all** 4,290 directions are known. Nudging each number would take about a second, more than a thousand times as long. For the classifier further down, with its 920,130 numbers, it would be hopeless.

**A little history.** A Finnish student, Seppo Linnainmaa, described the method in his master's thesis in 1970. In 1986 a paper by Rumelhart, Hinton and Williams made it famous for training neural networks, under the name *backpropagation*.

### The words used on this page

| Term | Meaning |
|---|---|
| Tensor | a table of numbers of any shape. A single number is the smallest one |
| Loss | one number that says how wrong the network is |
| Gradient | for each number: how much would the loss change if this number grew a little? |
| Parents | the tensors from which another one was calculated |
| Forward, backward | calculating the answer, and then working out the gradients |

## A worked example

Here is one tiny neuron. It guesses `w × x + b`, and the target is 4. The loss is the error squared.

![One neuron, with every value and gradient](images/neuron.png)

**Left to right, it calculates.** 2 × 3 = 6, minus 1 is 5, minus the target is 1, squared is 1.

**Right to left, it works out the blame.** Each step has one simple rule:

| Step | Rule | Here |
|---|---|---|
| power 2 | multiply by 2 × the input | 1 × 2 × 1 = **2** |
| + | pass the gradient on, unchanged | **2** to both sides |
| × | multiply by the *other* side | *w* gets 2 × 3 = **6**, *x* gets 2 × 2 = **4** |

A gradient of 6 for *w* means: raise *w* by 0.01, and the loss goes up by about 0.06. So to make the loss smaller, lower *w*.

That is all there is to it. A big network is this picture, repeated many times.

**Why is "+" allowed to pass the gradient on unchanged?** If you add 1 to one side of a sum, the result grows by exactly 1. So whatever the result is blamed for, each side is blamed for just as much. With "×", raising *w* by 1 raises the result by *x*. That is why each side gets the other one as a factor.

This is called the **chain rule**: the effect of a number on the end result is its effect on the next step, times the effect of that step on the end result.

## How the code works

### Every operation remembers how to go backwards

This is multiplication in [tensor.py](src/autodiff/tensor.py). It works out the answer, and also stores its parents and its rule:

```python
def __mul__(self, other):
    other = wrap(other)
    return Tensor(self.data * other.data, (self, other), "×", lambda g: (g * other.data, g * self.data))
```

There are 13 rules like this one. Everything else, such as subtraction, division and averages, is built from them and needs no rule of its own.

These are all 13 rules. In each of them, `g` is the gradient that arrives from the right:

| Operation | Going forwards | Going backwards |
|---|---|---|
| `a + b` | add | `g` to both |
| `a * b` | multiply | `g * b` to a, `g * a` to b |
| `a ** n` | power | `g * n * a ** (n - 1)` |
| `a @ b` | multiply two tables | `g @ bᵀ` to a, `aᵀ @ g` to b |
| `exp` | e to the power of each number | `g ×` the result |
| `log` | natural logarithm | `g / a` |
| `tanh` | squash between −1 and 1 | `g × (1 − result²)` |
| `relu` | negative numbers become 0 | `g` where the number was positive, 0 elsewhere |
| `sum` | add everything up | copy `g` to every place |
| `reshape` | the same numbers in another shape | bring `g` back into the old shape |
| `T` | swap rows and columns | swap them back |
| `rows` | pick some rows of a table | add `g` to the rows that were picked |
| `log_softmax` | turn scores into log chances | `g −` chance `×` the sum of `g` |

### Then walk backwards

```python
self.grad = np.ones_like(self.data)
for t in reversed(order):
    if t.back:
        for parent, g in zip(t.parents, t.back(t.grad)):
            g = fit(g, parent.shape)
            parent.grad = g if parent.grad is None else parent.grad + g
```

Two details in there are easy to miss, and both cause wrong answers without any error message:

- **A number used twice gets blamed twice.** The two gradients must be added, not overwritten.
- **NumPy quietly copies.** Add one row of 4 numbers to a table with 100 rows, and each number was used 100 times. Its gradient has to be added up over all of them. That is what `fit` does.

**The first detail, as a picture.** Here *x* = 3 is used three times, twice in the product and once in the sum:

![One number that is used three times](images/used-three-times.png)

The product sends back 3 and 3, and the sum sends back 1. Together that is **7**. If the code overwrote the gradient, only the last one to arrive would be left, and the network would quietly learn the wrong thing.

**The order matters too.** A number may only pass on its blame when it has received all of it. So before the walk begins, `history` puts all tensors into an order in which parents always come before their children. Reading that list from the end guarantees that nothing is passed on too early.

### From gradients to learning

The gradient only says which way to go. The size of the step is decided by a learning rule in [nn.py](src/autodiff/nn.py):

- **SGD** takes a step in proportion to the gradient. A gradient of 100 gives a step 10,000 times as large as one of 0.01.
- **Adam** looks at the typical size of recent gradients and divides by it. In the example above, both numbers would move by exactly the same amount in the first step. That is useful in a network where some numbers have large gradients and others tiny ones.

## Watching it learn

A network with 354 numbers learns to separate two shapes. The black line is where it changes its mind.

![Learning to separate two shapes](images/learning.png)

After 40 steps it has found a nearly straight line. After 500 it has bent the line around both shapes. The bends come from the `tanh` between the layers. Without it, the line could never be anything but straight.

## A real test: film reviews

[reviews.py](src/autodiff/reviews.py) trains a classifier on SST-2 with this engine and nothing else. It gives each word a vector of 64 numbers, averages them, and passes the average through a small network. That is 920,130 numbers to learn.

| Method | Accuracy on 872 new sentences | 95% interval |
|---|---|---|
| [Logistic regression](https://github.com/bhargav0823aus-rgb/sentiment-analysis-using-logistic-regression) | 81.4% | 79.0 to 84.1 |
| **This network** | **82.1%** | 79.6 to 84.8 |

A little better, but the intervals overlap, so it may just be luck. Averaging the words still throws away their order, which is the real limit.

![Training](results/reviews.png)

The two charts show **overfitting**. The loss on the training data keeps falling, but accuracy on held-back sentences peaks at round 3 and then slips. The version from round 3 is the one I tested.

### Why the last step is so simple

A classifier ends with one score for each answer. Suppose the scores are 2, 1 and 0, and the first answer is right. As chances, that is 66.5%, 24.5% and 9.0%, and the loss is −log(0.665) = 0.41. The gradient of the scores turns out to be

`(0.665 − 1, 0.245 − 0, 0.090 − 0) = (−0.335, +0.245, +0.090)`

It is the chance that the network gave, minus the truth. The right answer is pushed up, the wrong ones are pushed down, and the push is strongest where the network was most wrong.

## How I know the gradients are right

- **Small nudges.** For 15 different calculations, the tests change each input a tiny bit, see how much the result moves, and compare that with the gradient.
- **PyTorch.** A three-layer network gives the same gradients here and in PyTorch, to six decimal places. So does the Adam learning rule.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 53 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]            # the tests also need PyTorch, to compare with
python -m pytest
python -m autodiff.plots         # the pictures need Graphviz
python download.py               # 3 MB, only for the film reviews
python -m autodiff.reviews       # about 4 minutes
```

```python
from autodiff.tensor import Tensor

w, x, b = Tensor(2.0), Tensor(3.0), Tensor(-1.0)
loss = (w * x + b - 4.0) ** 2
loss.backward()
w.grad    # 6.0
```

## Questions you might ask

**What is the difference to micrograd?** Micrograd works on single numbers, which is ideal for understanding the idea. For the film reviews, that would mean millions of separate objects for each step. Here each object is a whole table, and NumPy does the arithmetic in one go. The price is the extra care with copied rows that is described above.

**What does PyTorch do in addition?** The principle is the same. PyTorch adds a rule for hundreds of operations, runs on graphics cards, and frees memory as soon as it is no longer needed.

**Why does the network need a bend between the layers?** Two straight layers in a row can always be replaced by a single one. Only the bend, `relu` or `tanh`, makes the second layer worth having.

**What would come next?** Convolutions, and letting go of the history while walking backwards, so that larger networks fit into memory.

## Limits

It runs on the CPU only, has no convolutions, and keeps the whole history of a calculation in memory. It is for learning, not for real work.

## Credits

- Inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), which works on single numbers. This version works on whole tables of numbers.
- Iyyer et al., *Deep Unordered Composition Rivals Syntactic Methods for Text Classification* (2015), for the averaging network
- Kingma and Ba, *Adam* (2014)
- SST-2: Socher et al. (2013)
