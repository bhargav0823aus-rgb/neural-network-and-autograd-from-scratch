# Code map: Neural Network and Autograd From Scratch

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [tensor.py](../src/autodiff/tensor.py) | The engine: numbers that remember how they were made. | nothing else here |
| [nn.py](../src/autodiff/nn.py) | Layers and learning rules, built on the engine. | [tensor.py](#tensorpy) |
| [draw.py](../src/autodiff/draw.py) | Turns a calculation into a picture. | nothing else here |
| [reviews.py](../src/autodiff/reviews.py) | Trains a real classifier with this engine. | [groups.py](#groupspy), [nn.py](#nnpy), [tensor.py](#tensorpy) |
| [groups.py](../src/autodiff/groups.py) | Works out which training snippets were cut from the same sentence. | nothing else here |
| [plots.py](../src/autodiff/plots.py) | Draws the neuron and the learning pictures. | [draw.py](#drawpy), [nn.py](#nnpy), [tensor.py](#tensorpy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## tensor.py

The engine: numbers that remember how they were made.

Each `Tensor` holds its numbers in `data`, and after `backward()` also its gradient in `grad`. If it was calculated from others, it knows them as `parents`, and it has a small function `back` that says how to pass a gradient on to them.

The rules come first, then the operations that are built from them, and the engine itself comes last. It is surprisingly short: `history` finds the right order, and `backward` follows it from the end to the beginning.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`fit()`](../src/autodiff/tensor.py#L10) | Adds up a gradient that belongs to a number which was copied<br>*Takes* `g`, `shape` | NumPy quietly copies small tables to match large ones | `Tensor.backward` |
| [`class Tensor`](../src/autodiff/tensor.py#L20) | A table of numbers that knows its history | Everything in this project is made of these | `Averager.__init__` in reviews.py, `Layer.parameters` in nn.py, `Linear.__init__` in nn.py, `learning` in plots.py and 2 more |
| [`.__init__()`](../src/autodiff/tensor.py#L21) | Stores the numbers, the parents and the rule for going back<br>*Takes* `data`, `parents=()`, `op=''`, `back=None`, `name=''` | This is the memory that makes gradients possible | runs when you create one |
| [`.__add__()`](../src/autodiff/tensor.py#L28) | Adds two tensors and remembers both<br>*Takes* `other` | Going back, each side simply gets the gradient unchanged | runs for `a + b` |
| [`.__mul__()`](../src/autodiff/tensor.py#L32) | Multiplies two tensors, number by number, and remembers both<br>*Takes* `other` | Going back, each side gets the gradient times the other side | runs for `a * b` |
| [`.__pow__()`](../src/autodiff/tensor.py#L36) | Raises every number to a fixed power<br>*Takes* `n` | Needed for squared errors, and division is built from it | runs for `a ** n` |
| [`.__matmul__()`](../src/autodiff/tensor.py#L39) | Multiplies two tables in the way that network layers do<br>*Takes* `other` | The most important step in a network, and where most of the time goes | runs for `a @ b` |
| [`.exp()`](../src/autodiff/tensor.py#L43) | e to the power of each number | Its gradient is its own answer | the tests, or you |
| [`.log()`](../src/autodiff/tensor.py#L47) | Takes the natural logarithm of every number | Turns a chance into a loss: the smaller the chance, the larger the loss | the tests, or you |
| [`.tanh()`](../src/autodiff/tensor.py#L50) | Squashes numbers between -1 and 1 | One of the two bends between layers | `Network.__call__` in nn.py, between the layers |
| [`.relu()`](../src/autodiff/tensor.py#L54) | Replaces negative numbers with zero | The other bend, and the simpler one | `Network.__call__` in nn.py, between the layers |
| [`.sum()`](../src/autodiff/tensor.py#L58) | Adds up all numbers, or along one direction<br>*Takes* `axis=None`, `keepdims=False` | Copies the gradient back to every number | `.mean()`, `Averager.__call__` in reviews.py, `cross_entropy` |
| [`.reshape()`](../src/autodiff/tensor.py#L65) | Changes the shape without changing the numbers<br>*Takes* `*shape` | The gradient is reshaped back | the tests, or you |
| [`.T()`](../src/autodiff/tensor.py#L69) | Swaps rows and columns, like tipping a table on its side | Table multiplication only works when the shapes line up | the tests, or you |
| [`.rows()`](../src/autodiff/tensor.py#L72) | Picks rows of a table by their numbers<br>*Takes* `ids` | This is how word vectors are looked up | `Averager.__call__` in reviews.py |
| [`.log_softmax()`](../src/autodiff/tensor.py#L80) | Turns scores into log chances | Done in one step to avoid numbers that are too large | `learning` in plots.py, `cross_entropy` |
| [`.__neg__()`](../src/autodiff/tensor.py#L89) | Changes the sign of every number | Built from multiplication by -1, so it needs no rule of its own | runs for `-a` |
| [`.__sub__()`](../src/autodiff/tensor.py#L92) | Subtracts one tensor from another<br>*Takes* `other` | Built from addition and a change of sign, so it needs no rule of its own | runs for `a - b` |
| [`.__rsub__()`](../src/autodiff/tensor.py#L95) | Subtracts a tensor from a plain number<br>*Takes* `other` | Lets you write 1 - x | runs for `1 - a` |
| [`.__truediv__()`](../src/autodiff/tensor.py#L98) | Divides one tensor by another<br>*Takes* `other` | Built from multiplication and a power of -1, so it needs no rule of its own | runs for `a / b` |
| [`.mean()`](../src/autodiff/tensor.py#L101) | Averages all numbers, or along one direction<br>*Takes* `axis=None`, `keepdims=False` | Built from sum, so it needs no rule of its own | the tests, or you |
| [`.history()`](../src/autodiff/tensor.py#L106) | Lists everything that led to this tensor, oldest first | The backward walk needs the right order | `.backward()`, `to_dot` in draw.py |
| [`.backward()`](../src/autodiff/tensor.py#L119) | Fills in the gradient of every tensor in the history | The heart of the project: the chain rule, automated | `learning` in plots.py, `neuron` in plots.py, `main` in reviews.py |
| [`wrap()`](../src/autodiff/tensor.py#L133) | Turns a plain number into a tensor<br>*Takes* `x` | Lets you mix numbers and tensors | `Tensor.__add__`, `Tensor.__mul__`, `Tensor.__rsub__`, `Tensor.__sub__` and 1 more |
| [`cross_entropy()`](../src/autodiff/tensor.py#L137) | Measures how wrong a classifier is<br>*Takes* `scores`, `answers` | The loss used in every example here | `learning` in plots.py, `main` in reviews.py |

## nn.py

Layers and learning rules, built on the engine.

`Layer` is what makes networks convenient. Its only method, `parameters`, looks through everything that a layer contains and collects all tensors. So a learning rule can be given a whole network at once.

`SGD` and `Adam` change the numbers in place, directly in `data`. That step must not become part of the history, or the next backward walk would go through it as well.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Layer`](../src/autodiff/nn.py#L7) | Anything with numbers to learn | Gives every layer the same way to list them | `Averager` in reviews.py, `Linear`, `Network` |
| [`.parameters()`](../src/autodiff/nn.py#L8) | Collects all learnable numbers, also from layers inside | The learning rule needs the full list | `learning` in plots.py, `main` in reviews.py |
| [`class Linear`](../src/autodiff/nn.py#L19) | Multiplies by a table and adds a shift | The basic layer of every network | `Network.__init__` |
| [`.__init__()`](../src/autodiff/nn.py#L20) | Fills the table with small random numbers<br>*Takes* `n_in`, `n_out`, `rng` | The right size keeps signals from fading or exploding | runs when you create one |
| [`.__call__()`](../src/autodiff/nn.py#L25) | Multiplies the input by the table and adds the shift<br>*Takes* `x` | Defining it under this name lets you write layer(x) | runs when you call the object, as in `x(...)` |
| [`class Network`](../src/autodiff/nn.py#L29) | Linear layers with a bend between them | Without the bends, it could only draw straight lines | `Averager.__init__` in reviews.py, `learning` in plots.py |
| [`.__init__()`](../src/autodiff/nn.py#L32) | Creates one linear layer for each pair of neighbouring sizes<br>*Takes* `sizes`, `rng`, `bend='relu'` | You give the sizes as a list, such as [2, 16, 2] | runs when you create one |
| [`.__call__()`](../src/autodiff/nn.py#L36) | Runs all layers in order<br>*Takes* `x` | Lets you write network(x) | runs when you call the object, as in `x(...)` |
| [`class SGD`](../src/autodiff/nn.py#L44) | Moves every number a little against its gradient | The simplest learning rule, and the one to understand first | the tests, or you |
| [`.__init__()`](../src/autodiff/nn.py#L47) | Stores the numbers to change and the step size<br>*Takes* `parameters`, `rate` | Set once before training | runs when you create one |
| [`.step()`](../src/autodiff/nn.py#L50) | Moves every number against its gradient | Called after every backward | the tests, or you |
| [`class Adam`](../src/autodiff/nn.py#L55) | Gives every number its own step size | Usually learns faster than SGD | `learning` in plots.py, `main` in reviews.py |
| [`.__init__()`](../src/autodiff/nn.py#L58) | Stores the numbers and two running averages<br>*Takes* `parameters`, `rate=0.001`, `shrink=0.0` | Adam needs to remember recent gradients | runs when you create one |
| [`.step()`](../src/autodiff/nn.py#L62) | Updates the averages and moves every number | Called after every backward | `learning` in plots.py, `main` in reviews.py |

## draw.py

Turns a calculation into a picture.

It walks through the same history as `backward` and writes one box for each tensor and one circle for each operation. That is how the picture of the neuron in the README was made.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`to_dot()`](../src/autodiff/draw.py#L4) | Writes the history as a Graphviz file with values and gradients<br>*Takes* `result` | Produces the picture of one neuron | `neuron` in plots.py |

## reviews.py

Trains a real classifier with this engine.

This is the proof that the engine works on something real. The words of a review are looked up in a table of vectors, averaged, and passed through a small network. All gradients, also those for the word vectors, come from `tensor.py`.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class Averager`](../src/autodiff/reviews.py#L22) | Averages the word vectors of a review and passes them through a network | A simple model that works well | `main` |
| [`.__init__()`](../src/autodiff/reviews.py#L23) | Creates the word vectors and the network<br>*Takes* `vocab`, `size`, `hidden`, `rng` | All of them are learned | runs when you create one |
| [`.__call__()`](../src/autodiff/reviews.py#L27) | Scores a group of reviews, hiding some words while learning<br>*Takes* `ids`, `rng=None`, `drop=0.3` | Hiding words stops it from leaning on just a few | runs when you call the object, as in `x(...)` |
| [`pad()`](../src/autodiff/reviews.py#L36) | Fills short reviews up to the same length<br>*Takes* `rows` | A table needs rows of equal length | `main`, `right` |
| [`load()`](../src/autodiff/reviews.py#L43) | Reads the reviews and their labels<br>*Takes* `split` | From the SST-2 data set | `main` |
| [`right()`](../src/autodiff/reviews.py#L48) | Says which answers are right<br>*Takes* `model`, `rows`, `y` | Used for checking and for the final test | `main` |
| [`main()`](../src/autodiff/reviews.py#L56) | Trains, keeps the best round, and tests it | Produces the numbers in the README | you, from the command line |

## groups.py

Works out which training snippets were cut from the same sentence.

The snippets are sorted from long to short. Each one is compared with the longer ones: if it is found inside one of them, it joins that group, and otherwise it starts a new group. To avoid comparing everything with everything, it only looks at groups that contain the rarest word of the snippet.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`group_by_sentence()`](../src/autodiff/groups.py#L10) | Gives every snippet a group number, shared by all snippets of one sentence<br>*Takes* `texts` | Pieces of one sentence must not land in both training and checking, or the check is far too easy | `main` in reviews.py |

## plots.py

Draws the neuron and the learning pictures.

The picture of the two crescent shapes is made by training a small network and stopping at three moments to draw the line where it changes its mind.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`neuron()`](../src/autodiff/plots.py#L23) | Draws one neuron with every value and gradient | The worked example in the README | `main` |
| [`moons()`](../src/autodiff/plots.py#L39) | Makes two crescent shapes of points<br>*Takes* `n=300`, `seed=0` | A problem that a straight line cannot solve | `learning` |
| [`learning()`](../src/autodiff/plots.py#L47) | Trains a small network and draws it at three moments | Shows the line bending as it learns | `main` |
| [`main()`](../src/autodiff/plots.py#L73) | Draws the neuron, the learning steps and the training curves | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L13) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_autodiff.py](../tests/test_autodiff.py)**

- Every rule matches small nudges
- A whole network matches pytorch
- Adam matches pytorch
- One neuron by hand
- Learns what a straight line cannot
- Very long histories do not crash
- Averager ignores the filler
