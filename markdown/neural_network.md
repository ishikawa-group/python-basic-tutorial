# Neural networks
* In this lecture, we will learn the basics of the neural network (NN).
* The convolutional neural network (CNN) and some techniques for the training (dropout, batch normalization) are explained in [Convolutional neural networks](./neural_network_cnn.md).

## Perceptron
* The perceptron is one of the simplest artificial neural network (ANN) architectures.
* It is made of an artificial neuron called a linear threshold unit (LTU). The inputs and the output of an LTU are numbers, and each input has a weight $w$.
* First, the LTU calculates the weighted sum of its inputs ($z = w_1x_1 + w_2x_2 + \cdots + w_n x_n = {\bf w}^T\cdot{\bf x}$). Then, it applies a step function to the sum and outputs the result: $h_w({\bf x}) = {\rm step}(z) = {\rm step}({\bf w}^T\cdot{\bf x})$.
* The following two step functions are often used in perceptrons.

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

* A single LTU can be used for simple linear binary classification. It calculates the weighted sum of the inputs. If the result is larger than a threshold, it outputs the positive class. Otherwise, it outputs the negative class.
* For example, a single LTU can classify iris flowers from the petal length and width. Training an LTU means finding the right values of the weights $w_0$, $w_1$, and $w_2$.

### Multi-layer perceptron
* A multi-layer perceptron (MLP) usually has three kinds of layers. The first is one input layer, which only passes the inputs to the next layer. Then there are one or more layers of LTUs (called *hidden layers*), and one last layer of LTUs (called the output layer).
* Every layer except the output layer has a bias neuron, and it is fully connected to the next layer. When an ANN has two or more hidden layers, it is called a *deep neural network*.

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
* In PyTorch, the backpropagation is done by one line, `loss.backward()` (see the example in [PyTorch](./pytorch.md)).

```{image} ../fig/backpropagation.png
:width: 70%
:align: center
```

### Activation function
* To make the backpropagation work well, its authors made an important change to the MLP: they replaced the step function with the sigmoid function, $\sigma(z) = 1/(1+\exp(-z))$.
* The step function has only flat parts, so there is no gradient to use. However, the sigmoid function has a nonzero derivative everywhere, so the gradient descent can make some progress at every step.
* The backpropagation can also be used with other activation functions instead of the sigmoid function.
* The following two activation functions are popular.
1. The hyperbolic tangent function (tanh)
    * Like the sigmoid function, ${\rm tanh}(z) = 2\sigma(2z) -1$ is an S-shaped, continuous and differentiable function. However, its output is from -1 to 1, while the output of the sigmoid function is from 0 to 1.
2. The rectified linear unit (ReLU)
    * ${\rm ReLU}(z) = \max(0,z)$ is continuous, but it is not differentiable at $z=0$: the slope changes suddenly there, and this can make the gradient descent unstable. However, in practice, it works very well and it is fast to calculate. It also has no maximum output value, which reduces some problems in the gradient descent.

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
* An MLP is often used for classification. In that case, each output corresponds to a different binary class.
* Let's consider the binary classification problem. In this problem, the machine learning model classifies each sample into 0 or 1.
* The classifier calculates the probability of the class for each sample. A good classifier has a small loss. In the binary classification problem, the binary cross entropy (BCE) loss is often used.

$$
BCE = -\frac{1}{N_{sample}}\sum_{i=1}^{N_{sample}}\left\{ y_i\ln p(y_i) + (1-y_i)\ln(1-p(y_i)) \right\}
$$

* Here, $y_i$ is the actual class label (e.g. 0 or 1) obtained from the labeled data. $p(y_i)$ is the probability of that class, calculated by the model. When $p(y_i)$ is close to $y_i$, the BCE loss is small.

## Next step
* In the [next page](./pytorch.md), we train the simplest neural network (one neuron) with PyTorch, following the four steps of [Backpropagation](#backpropagation).
