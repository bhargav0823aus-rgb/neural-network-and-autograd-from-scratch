# Tiny Autograd

<!-- series -->
*Project 13 of 20 in my NLP from scratch series. Previous: [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version) · next: [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory)*
<!-- /series -->

Every neural network learns the same way. Work out how wrong it is, then nudge its numbers in the direction that makes it less wrong. A network can have millions of numbers, so who works out all those directions?

Libraries such as PyTorch do it automatically. This project shows how, by building a small version from scratch in NumPy: an engine that takes ordinary maths and works out **every gradient by itself**. Then it uses that engine to train a real text classifier.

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

## How the code works

### Every operation remembers how to go backwards

This is multiplication in [tensor.py](src/autodiff/tensor.py). It works out the answer, and also stores its parents and its rule:

```python
def __mul__(self, other):
    other = wrap(other)
    return Tensor(self.data * other.data, (self, other), "×", lambda g: (g * other.data, g * self.data))
```

There are 13 rules like this one. Everything else, such as subtraction, division and averages, is built from them and needs no rule of its own.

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

## Watching it learn

A network with 354 numbers learns to separate two shapes. The black line is where it changes its mind.

![Learning to separate two shapes](images/learning.png)

After 40 steps it has found a nearly straight line. After 500 it has bent the line around both shapes. The bends come from the `tanh` between the layers. Without it, the line could never be anything but straight.

## A real test: film reviews

[reviews.py](src/autodiff/reviews.py) trains a classifier on SST-2 with this engine and nothing else. It gives each word a vector of 64 numbers, averages them, and passes the average through a small network. That is 920,130 numbers to learn.

| Method | Accuracy on 872 new sentences | 95% interval |
|---|---|---|
| Logistic regression ([my earlier project](https://github.com/bhargav0823aus-rgb/good-review-bad-review)) | 81.4% | 79.0 to 84.1 |
| **This network** | **82.1%** | 79.6 to 84.8 |

A little better, but the intervals overlap, so it may just be luck. Averaging the words still throws away their order, which is the real limit.

![Training](results/reviews.png)

The two charts show **overfitting**. The loss on the training data keeps falling, but accuracy on held-back sentences peaks at round 3 and then slips. The version from round 3 is the one I tested.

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

## Limits

It runs on the CPU only, has no convolutions, and keeps the whole history of a calculation in memory. It is for learning, not for real work.

## Credits

- Inspired by Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), which works on single numbers. This version works on whole tables of numbers.
- Iyyer et al., *Deep Unordered Composition Rivals Syntactic Methods for Text Classification* (2015), for the averaging network
- Kingma and Ba, *Adam* (2014)
- SST-2: Socher et al. (2013)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. **Tiny Autograd**: automatic differentiation (you are here)
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
