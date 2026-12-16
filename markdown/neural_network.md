# Neural networks
* In this lecture, we will learn the basics of the neural network (NN).
* The convolutional neural network (CNN) and some techniques for the training (dropout, batch normalization) are explained in the [next page](./neural_network_cnn.md).

## Perceptron
* The perceptron is one of the simplest artificial neural network (ANN) architectures.
* It is based on a artificial neuron called a linear threshold unit (LTU): the inputs and output are numbers and each input connection is associated with a weight $w$.
* The LTU computes a weighted sum of its inputs ($z = w_1x_1 + w_2x_2 + \cdots + w_n x_n = {\bf w}^T\cdot{\bf x}$), then applies a step function to sum and outputs the result: $h_w({\bf x}) = {\rm step}(z) = {\rm step}({\bf w}^T\cdot{\bf x})$.
* Common step function used in perceptrons are 

\begin{align*}
{\rm heaviside}(z)= \left\{
    \begin{matrix}
        0 \hspace{15pt}\text{if}\hspace{5pt}z \lt 0 \\
        1 \hspace{15pt}\text{if}\hspace{5pt}z \ge 0
    \end{matrix}
\right.
\\
\\
{\rm sgn}(z)= \left\{
    \begin{matrix}
        -1 \hspace{15pt}\text{if}\hspace{5pt}z \lt 0 \\
         0 \hspace{15pt}\text{if}\hspace{5pt}z = 0 \\
         1 \hspace{15pt}\text{if}\hspace{5pt}z \gt 0
    \end{matrix}
\right.
\end{align*}

```{image} ../fig/perceptron.png
:width: 60%
:align: center
```

* A single LTU can be used for simple linear binary classification. It computes a linear combination of the inputs and if the result exceeds a threshold. Otherwise it outputs the positive class or else outputs the negative class.
* For example, you can use a single LTU to classify iris flowers based on the petal length and width. Training an LTU means finding the right values for weights $w_0$, $w_1$, and $w_2$.

### Multi-layer perceptron
* An multi-layer perceptron (MLP) typically has a following architecture: one (passthrough) input layer, one or more layers of LTUs (called *hidden layers*), and one final layer of the LTUs (called the output layer).
* Every layer except the output layer includes a bias neuron and is fully connected to the next layer. When an ANN has two or more hidden layers, it is called a *deep neural network*.

```{image} ../fig/mlp.png
:width: 70%
:align: center
```

### Backpropagation
* The training of a neural network is to find the weights that make the output close to the answer.
* How far the output is from the answer is measured with a number called the **loss** (see [Loss function](#loss-function) below). So, the training is to make the loss small.
* The training repeats the following four steps.
    1. **Forward**: put the data into the network and calculate the output, from the input layer to the output layer.
    2. **Loss**: calculate the loss from the output and the answer.
    3. **Backward**: calculate the **gradient** of the loss for every weight. The gradient $\partial L / \partial w$ shows how much the loss $L$ changes when the weight $w$ is made a little larger.
    4. **Update**: change every weight a little, in the direction that makes the loss smaller.

$$
w \leftarrow w - \eta \frac{\partial L}{\partial w}
$$

* $\eta$ is a small number called the *learning rate*. It decides the size of one update.
* When the gradient is positive, a larger weight makes the loss larger, so the weight is made smaller. When the gradient is negative, the weight is made larger. This method is called the *gradient descent*.

**Example with one weight**
* Let's take the simplest network: one neuron with one weight, so the output is $wx$. The data is $x = 2$ and the answer is $y = 6$, so the right weight is $w = 3$.
* We start from $w = 1$. The loss is $L = (wx - y)^2$ and the learning rate is $\eta = 0.05$.
    1. Forward: the output is $wx = 1 \times 2 = 2$
    2. Loss: $L = (2 - 6)^2 = 16$
    3. Backward: the gradient is $\partial L / \partial w = 2(wx - y)x = 2 \times (2 - 6) \times 2 = -16$
    4. Update: $w \leftarrow 1 - 0.05 \times (-16) = 1.8$
* The weight came closer to 3. When the four steps are repeated, the loss becomes smaller and the weight goes to 3.

| Repeat | $w$ | Output | Loss |
|:------:|:---:|:------:|:----:|
| 1  | 1.00 | 2.00 | 16.00 |
| 2  | 1.80 | 3.60 | 5.76 |
| 3  | 2.28 | 4.56 | 2.07 |
| 10 | 2.98 | 5.96 | 0.00 |

**Why is it called "back" propagation?**
* A real network has many weights in many layers, so we cannot write the gradient of each weight by hand as above.
* The **backpropagation** is the algorithm that calculates the gradients of all the weights. It first calculates the gradients at the output layer. Then it uses them to calculate the gradients of the layer before it (with the chain rule of the derivative), and this is repeated until the input layer.
* So, the calculation goes from the output to the input: the opposite direction to the forward calculation (the red arrows in the figure below).
* This algorithm was published by D. E. Rumelhart et al. in 1986. It made the training of MLPs possible.
* In PyTorch, the backpropagation is done by one line, `loss.backward()` (see the example at the end of this page).

```{image} ../fig/backpropagation.png
:width: 70%
:align: center
```

### Activation function
* In order for the backpropagation to work properly, the authors made a key change to the MLP's architecture: they replaced the step function with the sigmoid function, $\sigma(z) = 1/(1+\exp(-z))$.
* This was an important change, because the step function contains only flat segments, so there is no gradient to work with. However, the sigmoid function has a well-defined nonzero derivative everywhere, allowing gradient descent to make some progress at every step.
* The backpropagation algorithm may be used with other activation functions, instead of the sigmoid function.
* Two popular activation functions are:
1. The hyperbolic tangent function (tanh)
    * Just like the sigmoid function, ${\rm tanh}(z) = 2\sigma(2z) -1$ is S-shaped, continuous and differentiable function. However, its output value ranges from -1 to 1, instead of 0 to 1 in the sigmoid function.
2. The rectified linear unit (ReLU)
    * ${\rm ReLU}(z) = \max(0,z)$ is continuous but unfortunately not differentiable at $z=0$ (the slope changes 
      abruptly, which can make gradient descent bounce around). However, in practice, it works very well and has the advantage of being fast to compute. It does not have a maximum output value also helps reduce some issues during gradient descent.

```{image} ../fig/activation.png
:width: 100%
:align: center
```

### Loss function
* The **loss function** measures how far the output of the network is from the answer. The training makes the loss small.
* Different loss functions are used for different problems. Two typical ones are the following.

**Mean squared error (MSE) loss**
* It is used when the answer is a number (such a problem is called the *regression*).

$$
MSE = \frac{1}{N_{sample}}\sum_{i=1}^{N_{sample}}\left( \hat{y}_i - y_i \right)^2
$$

* Here, $y_i$ is the answer of the $i$-th data, and $\hat{y}_i$ is the output of the network for it. When the outputs are close to the answers, the MSE loss is small.

**Binary cross entropy (BCE) loss**
* An MLP is often used for classification, with each output corresponding to a different binary class.
* Let's consider the binary classification problem, in which the machine learning model tries to categorize the sample either into 0 or 1.
* The classifier tries to calculate the probability for categorizing the sample data. Good classifier has lower loss function, and in binary classification problem the binary cross entropy (BCE) loss is often used.

$$
BCE = -\frac{1}{N_{sample}}\sum_{i=1}^{N_{sample}}\left\{ y_i\ln p(y_i) + (1-y_i)\ln(1-p(y_i)) \right\}
$$

* Here, $y_i$ is the actual class label (e.g. 0 or 1) obtained from the labeled data. $p(y_i)$ is the probability of that class, calculated from the model. When $p(y_i)$ is close to $y_i$, the BCE loss is small.

## Example: the simplest neural network with PyTorch
* The following is the simplest example of the training with PyTorch: **one neuron** learns the rule $y = 2x + 1$ from four data.
* It can be executed by itself in a code cell of Google Colab. PyTorch is explained in detail in [PyTorch](./pytorch.md). Here, just see the flow of the training.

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

* What the code does:
  - **Data**: `torch.tensor` makes a *tensor*, which is like the array of numpy. There are four data, and each of them has one number (so they are written as `[1.0]`, `[2.0]`, ...). The answers follow $y = 2x + 1$, but this rule is not given to the model.
  - **Model**: `nn.Linear(1, 1)` is one neuron with 1 input and 1 output. It calculates $wx + b$ ($w$: weight, $b$: bias). No activation function is used here. At first, $w$ and $b$ are random numbers.
  - **Optimizer**: it updates $w$ and $b$ of the model. `SGD` is the gradient descent, and `lr` is the learning rate $\eta$.
  - **Training**: the four numbered lines are the four steps explained in [Backpropagation](#backpropagation). They are repeated 500 times. The loss is the MSE loss explained above: the average of (output − answer)². `optimizer.zero_grad()` clears the gradients of the previous step.
  - `.item()` gets the number in a tensor.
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
* A real neural network has many neurons and layers, but the flow of the training is the same. The GAN and the Transformer in the later pages are also trained with these four steps, with larger models and data.
