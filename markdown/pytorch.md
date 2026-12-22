# PyTorch Basics
* PyTorch is a deep learning library originally developed by Meta (Facebook).
* It provides tensors, which are like NumPy arrays but can also be used on GPU.
* It also calculates the gradients automatically (automatic differentiation), which is needed to train neural networks.
* In this page, we first train the simplest neural network. After that, the functions of PyTorch used in the later pages are explained one by one.

## First example: training one neuron
* The following is the simplest example of the training with PyTorch: **one neuron** learns the rule $y = 2x + 1$ from four data.
* It can be executed by itself in a code cell of Google Colab.

```python
import torch
from torch import nn

# Data: 4 pairs of the input x and the answer y (the rule is y = 2x + 1)
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])

# Model: one neuron (1 input, 1 output). It calculates w * x + b
model = nn.Linear(1, 1)

# Optimizer: it updates w and b of the model
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)

# Training
for step in range(500):
    output = model(x)                  # 1. forward: calculate the output
    loss = ((output - y) ** 2).mean()  # 2. loss: how far from the answer
    optimizer.zero_grad()
    loss.backward()                    # 3. backpropagation: calculate the gradients
    optimizer.step()                   # 4. update w and b
    if step % 100 == 0:
        print(f"Step {step}: loss = {loss.item():.4f}")

# Result
print(f"w = {model.weight.item():.2f}, b = {model.bias.item():.2f}")
```

* The following is printed.

```
Step 0: loss = 44.8122
Step 100: loss = 0.0026
Step 200: loss = 0.0001
Step 300: loss = 0.0000
Step 400: loss = 0.0000
w = 2.00, b = 1.00
```

* The loss becomes smaller, and the neuron finds $w = 2$ and $b = 1$ only from the data. This is the training.
* The values of the loss are different each time, because $w$ and $b$ start from random numbers. The result ($w = 2$, $b = 1$) is the same.
* The parts of the code are explained below.

### Data: tensor
* `torch.tensor` makes a *tensor*: a multi-dimensional array like the array of NumPy. It is used for the data and the weights of the model.
* In the example, there are four data, and each of them has one number (so they are written as `[1.0]`, `[2.0]`, ...). The answers follow $y = 2x + 1$, but this rule is not given to the model.
* A tensor has `shape` (its size) and `dtype` (the type of its values). You will see these two very often.

```python
import torch

x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
print(x.shape, x.dtype)  # torch.Size([4, 1]) torch.float32
print(x[1, 0])           # indexing -> tensor(2.)
print(x[1, 0].item())    # .item() gets the number in a tensor -> 2.0
print(x + 10)            # add 10 to every element
```

### Model
* `nn.Linear(1, 1)` is one neuron with 1 input and 1 output. It calculates $wx + b$ ($w$: weight, $b$: bias). No activation function is used here.
* At first, $w$ and $b$ are random numbers. They are in `model.weight` and `model.bias`.

### Optimizer
* The optimizer updates the weights of the model ($w$ and $b$ here) to make the loss small.
* `SGD` is the gradient descent, and `lr` is the learning rate $\eta$ (see [Backpropagation](./neural_network.md#backpropagation)).
* In the later pages, `Adam` is used instead of `SGD`: `torch.optim.Adam(model.parameters(), lr=0.001)`. It is an improved gradient descent and it is used in the same way.

### Training
* The four numbered lines are the four steps explained in [Backpropagation](./neural_network.md#backpropagation). They are repeated 500 times.
    1. `output = model(x)`: forward
    2. `loss = ...`: the MSE loss, the average of (output − answer)² (see [Loss function](./neural_network.md#loss-function))
    3. `loss.backward()`: backpropagation. PyTorch calculates the gradients of all the weights automatically.
    4. `optimizer.step()`: update the weights with the gradients
* `optimizer.zero_grad()` clears the gradients of the previous step. It is needed before `loss.backward()`.
* A real neural network has many neurons and layers, but the flow of the training is the same. The GAN and the Transformer in the later pages are also trained with these four steps, with larger models and data.

---

* The rest of this page explains the functions of PyTorch used in the later pages. You can come back here when they appear.

## Device (CPU / GPU)
* PyTorch can run on CPU or GPU. GPU is much faster for training.
* The following line gives `"cuda"` (GPU) when GPU is available, and `"cpu"` otherwise. The scripts of this tutorial use it.

```python
import torch
from torch import nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Move tensor/model to device
x = torch.tensor([1.0, 2.0]).to(device)
model = nn.Linear(2, 1).to(device)   # a small model, as an example
```

## nn.Module (defining models)
* A neural network is defined as a class that inherits from `nn.Module`. The layers are made in `__init__`, and the calculation is written in `forward`.

```python
import torch
from torch import nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 5)
        self.layer2 = nn.Linear(5, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)
        return x

model = SimpleModel()

x = torch.randn(4, 10)  # 4 samples, 10 features each
y = model(x)
print(y.shape)          # -> torch.Size([4, 1])
```

## nn.Sequential
* For a simple network, you can use `nn.Sequential` instead of a class. It applies the layers in the written order.

```python
from torch import nn

model = nn.Sequential(
    nn.Linear(10, 5),
    nn.ReLU(),
    nn.Linear(5, 1),
)
```

## Common Layers

| Layer | Example | Role |
|-------|---------|------|
| `nn.Linear` | `nn.Linear(128, 64)` | Fully connected layer |
| `nn.Flatten` | `nn.Flatten()` | Flatten each data to a 1D vector |

* The layers for images (`nn.Conv2d` etc.) are in [Convolutional neural networks](./neural_network_cnn.md).

## Activation Functions

| Function | Example | Output Range | Use Case |
|----------|---------|--------------|----------|
| `nn.ReLU` | `nn.ReLU()` | [0, ∞) | General purpose |
| `nn.LeakyReLU` | `nn.LeakyReLU(0.2)` | (-∞, ∞) | Keep a small gradient for negative inputs |
| `nn.Tanh` | `nn.Tanh()` | (-1, 1) | Image output |
| `nn.Sigmoid` | `nn.Sigmoid()` | (0, 1) | Binary classification |

## Loss Functions
* PyTorch has the loss functions as classes. For example, `nn.MSELoss()` gives the same value as `((output - y) ** 2).mean()` of the first example.
* The following two are used in the GAN pages.

```python
import torch
from torch import nn

# For binary classification (real/fake)
# The input is the probability, i.e. the output of Sigmoid
bce_loss = nn.BCELoss()
prediction = torch.tensor([0.9, 0.2])  # probabilities of "real" given by the model
target = torch.tensor([1.0, 0.0])      # labels: 1 (real), 0 (fake)
# The loss is small when the prediction is close to the label
print(bce_loss(prediction, target))    # tensor(0.1643)

# For regression (pixel-wise difference)
l1_loss = nn.L1Loss()
fake = torch.tensor([0.5, 0.0, -0.5])
real = torch.tensor([0.4, 0.2, -0.5])
print(l1_loss(fake, real))             # tensor(0.1000) = (0.1 + 0.2 + 0.0) / 3
```

## DataLoader
* `DataLoader` divides the data (a `Dataset`) into small groups called **mini-batches**, and gives them one by one in a `for` loop.
* `batch_size` is the number of data in one mini-batch. `shuffle=True` changes the order of the data randomly, and it is used for the training.

* The following is a very small example.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

# 4 samples: x -> y
x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
y = torch.tensor([0, 0, 1, 1])

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=2, shuffle=True)

for batch_x, batch_y in loader:
    print(batch_x, batch_y)
```

## torch.no_grad()
* Inside `with torch.no_grad():`, the gradients are not calculated, which saves memory. It is used for the inference: when the model is only used and not trained.

```python
import torch
from torch import nn

model = nn.Linear(2, 1)          # a small model, as an example
x = torch.tensor([[1.0, 2.0]])

model.eval()  # Set model to evaluation mode

with torch.no_grad():
    output = model(x)
print(output)

model.train()  # Set model back to training mode
```

* Some layers work differently in the training and in the evaluation: `nn.Dropout` is turned off, and `nn.BatchNorm2d` uses the values stored during the training (these two are explained in the [next page](./neural_network_cnn.md)). `model.eval()` and `model.train()` switch between them.

## Running the scripts of the following pages
* The pages [GAN basics](./gan_basic.md), [GAN advanced](./gan_advanced.md) and [Transformer](./transformer.md) make a program **step by step**. The first script (e.g. `mnist_gan00.py`) is a **skeleton**: only the flow of the program is written, as comments. The script of each step (`mnist_gan01.py`, `mnist_gan02.py`, ...) is the previous script with some code added or changed. Each script can be executed by itself.
* In the pages, only the added or changed part is shown. This part alone does not work when it is pasted into a code cell, so execute the whole script with `%run`. (The small examples in the pages can be executed by themselves.)
* The first scripts end with a short part named `Check`, which shows the result of that step. The next step replaces it.
* In Google Colab, do as follows.
  - To use GPU, choose the GPU runtime **before** downloading the repository (see [Environment setup](./setup.md)). Changing the runtime later deletes the downloaded files.
  - Download the repository once, move to the directory of the page (`gan` or `transformer`), and execute the scripts:
    ```
    !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
    %cd python-basic-tutorial/gan
    %run mnist_gan01.py
    ```
  - If the repository is already downloaded, only move to the directory, e.g. `%cd /content/python-basic-tutorial/gan`.
* On your own computer, run the following commands in the terminal, then execute the scripts like `python mnist_gan01.py`. The images are shown in a window; close the window to continue.
  ```bash
  git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  cd python-basic-tutorial
  pip install -r requirements.txt
  cd gan          # or: cd transformer
  ```
* The printed values, images and times in the pages come from one run on a CPU with 4 cores. The CPU of Google Colab may be slower. Your values can be different: they depend on the random numbers, on CPU or GPU, and on the version of PyTorch.
