# Convolutional neural networks
* In [Neural networks](./neural_network.md), we learned the basics of the neural network. In this page, we learn the convolutional neural network (CNN), which is often used for images.
* In an MLP, every neuron is connected to all the neurons of the previous layer. A CNN uses *convolutional layers* instead, which look at small local regions of the input.
* Some techniques for the training are also explained: how to avoid the overfitting, the dropout, and the batch normalization.
* The small codes in this page use PyTorch (see [PyTorch](./pytorch.md)). Each of them can be executed by itself.

```{image} ../fig/cnn.png
:width: 90%
:align: center
```

## Convolutional Layer
* A convolutional layer has small filters called *kernels*. A kernel slides across the input, and at each position it calculates the sum of the products of the kernel and the part of the input under it. The output is called a *feature map*.
* The values of the kernels are the weights: they are found by the training.

```
Input (5x5)              Kernel (3x3)           Output (3x3)
┌───┬───┬───┬───┬───┐    ┌───┬───┬───┐         ┌───┬───┬───┐
│ 1 │ 2 │ 3 │ 0 │ 1 │    │ 1 │ 0 │-1 │         │ ? │ ? │ ? │
├───┼───┼───┼───┼───┤    ├───┼───┼───┤    ──▶  ├───┼───┼───┤
│ 0 │ 1 │ 2 │ 1 │ 0 │    │ 1 │ 0 │-1 │         │ ? │ ? │ ? │
├───┼───┼───┼───┼───┤    ├───┼───┼───┤         ├───┼───┼───┤
│ 1 │ 0 │ 1 │ 2 │ 1 │    │ 1 │ 0 │-1 │         │ ? │ ? │ ? │
├───┼───┼───┼───┼───┤    └───┴───┴───┘         └───┴───┴───┘
│ 2 │ 1 │ 0 │ 1 │ 0 │
├───┼───┼───┼───┼───┤    Kernel slides across input,
│ 0 │ 1 │ 2 │ 0 │ 1 │    computing weighted sums
└───┴───┴───┴───┴───┘
```

* Key parameters:
  - **Kernel size** $K$: the size of the kernel (e.g. 3x3, 4x4)
  - **Stride** $S$: how many pixels the kernel moves at each step. Stride 2 makes the output half the size.
  - **Padding** $P$: zeros added around the input, to control the output size
* For an input of size $H_{in}$, the output size is:

$$
H_{out} = \frac{H_{in} - K + 2P}{S} + 1
$$

* In PyTorch, the layer is `nn.Conv2d`. The following layer makes a 64x64 image half the size: (64 - 4 + 2) / 2 + 1 = 32.

```python
import torch
from torch import nn

# 3 input channels (RGB), 16 output channels (= 16 kernels)
conv = nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1)

x = torch.randn(1, 3, 64, 64)  # 1 image, 3 channels, 64x64 pixels
print(conv(x).shape)           # torch.Size([1, 16, 32, 32])
```

* Why the convolution is good for images:
  - A kernel finds a local pattern (edge, corner, ...) anywhere in the image.
  - The same kernel is used at all positions, so the number of weights is small.

## Pooling Layers
* A pooling layer makes the feature map smaller, which reduces the calculation.
* **Max pooling** takes the maximum value of each window. It is the most common. **Average pooling** takes the average.

```python
import torch
from torch import nn

x = torch.tensor([[1.0, 2.0, 0.0, 1.0],
                  [3.0, 4.0, 1.0, 0.0],
                  [0.0, 1.0, 5.0, 6.0],
                  [2.0, 0.0, 7.0, 8.0]])
x = x.reshape(1, 1, 4, 4)  # 1 image, 1 channel, 4x4 pixels

pool = nn.MaxPool2d(2)     # 2x2 max pooling
print(pool(x))             # [[4., 1.], [2., 8.]]: the maximum of each 2x2 window
```

## Fully Connected Layers
* After the convolutional and pooling layers, the feature maps of each image are flattened into a 1D vector (`nn.Flatten`).
* The vector is passed to **fully connected (FC) layers**: the layers of the MLP (`nn.Linear`). The last FC layer usually has as many neurons as the classes.
* The following is a small CNN that classifies a 28x28 grayscale image into 10 classes.

```python
import torch
from torch import nn

model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),  # 1x28x28 -> 8x28x28
    nn.ReLU(),
    nn.MaxPool2d(2),                            # -> 8x14x14
    nn.Flatten(),                               # -> 8 * 14 * 14 = 1568 numbers
    nn.Linear(1568, 10),                        # -> 10 classes
)

x = torch.randn(1, 1, 28, 28)  # 1 image, 1 channel, 28x28 pixels
print(model(x).shape)          # torch.Size([1, 10])
```

## Avoiding the overfitting
* **Overfitting** occurs when a model learns the training data too well, including its noise, and does not learn the general patterns. Such a model is good for the training data but bad for new data.
* To find it, a part of the data (the **test data**) is not used for the training, and the model is checked with it. A sign of the overfitting is that the training loss decreases but the test loss increases.
* Common techniques to prevent it:
  - Use more training data, or data augmentation (for images: rotation, flipping, cropping)
  - Early stopping (stop the training when the test loss starts increasing)
  - Make the model smaller
  - Dropout (explained below)

## Dropout
* **Dropout** randomly sets a fraction $p$ (typically 0.5) of the neurons to zero at each training step.
* The network cannot depend on particular neurons, so it learns more robust features.

```{image} ../fig/dropout.png
:width: 60%
:align: center
```

* At the test, dropout is turned off and all the neurons are used. In the training, the outputs of the remaining neurons are multiplied by $1/(1-p)$, so that the average of the output is the same in both.

```python
import torch
from torch import nn

dropout = nn.Dropout(0.5)
x = torch.ones(8)

print(dropout(x))  # training: e.g. [2., 0., 0., 2., 2., 0., 2., 0.] (random)

dropout.eval()     # evaluation mode: dropout is turned off
print(dropout(x))  # [1., 1., 1., 1., 1., 1., 1., 1.]
```

## Batch Normalization
* The batch normalization makes the training stable and fast, by normalizing the inputs of each layer.
* For each mini-batch, the values are normalized to have mean 0 and variance 1, and then scaled and shifted with the learnable parameters $\gamma$ and $\beta$:

\begin{gather*}
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} \\
y_i = \gamma \hat{x}_i + \beta
\end{gather*}

where $\mu_B$ and $\sigma_B^2$ are the mean and variance of the mini-batch.

* For example, the values [100, 200, 150, 50] have the mean 125 and the variance 3125, so they become as follows ($\gamma = 1$ and $\beta = 0$ at first).

```python
import torch
from torch import nn

bn = nn.BatchNorm1d(1)  # for images, nn.BatchNorm2d is used
x = torch.tensor([[100.0], [200.0], [150.0], [50.0]])  # mini-batch of 4 data
print(bn(x))            # [[-0.4472], [1.3416], [0.4472], [-1.3416]]
```

## Exercise
1. Calculate the nine values (`?`) of the output in the figure of [Convolutional Layer](#convolutional-layer). Each value is the sum of the products of the kernel and the 3x3 part of the input under the kernel.
2. Calculate the output for the same input and kernel when the stride is 2. The kernel moves two cells at each step, so the output becomes 2x2.
3. Calculate the output size $H_{out}$ of the convolution in the following cases, with the formula in [Convolutional Layer](#convolutional-layer).
   * $H_{in} = 5$, $K = 3$, $S = 2$, $P = 0$ (the case of the exercise 2)
   * $H_{in} = 64$, $K = 4$, $S = 2$, $P = 1$. What is the size when this convolution is applied three times in a row?
4. When $K = 5$ and $S = 1$, what padding $P$ keeps the size ($H_{out} = H_{in}$)?

[answer](./answer.md#cnn)
