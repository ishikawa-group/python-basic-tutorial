# Convolutional neural networks
* In the [previous page](./neural_network.md), we learned the basics of the neural network. In this page, we learn the convolutional neural network (CNN), which is often used for images.
* Some techniques for the training are also explained: how to avoid the overfitting, the dropout, and the batch normalization.
* Convolutional Neural Networks (CNNs) are a class of deep neural networks specifically designed for processing 
  structured grid data, such as images.
* Unlike fully connected layers in MLPs where every neuron connects to all neurons in the previous layer, CNNs use *convolutional layers* that apply learnable filters to local regions of the input.

```{image} ../fig/cnn.png
:width: 90%
:align: center
```

## Convolutional Layer
* A convolutional layer applies a set of learnable filters (kernels) to the input. Each filter slides across the input and computes dot products, producing a *feature map*.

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
  - **Kernel size**: The size of the filter (e.g., 3x3, 4x4)
  - **Stride**: How many pixels the filter moves at each step. Stride=2 reduces spatial dimensions by half.
  - **Padding**: Adding zeros around the input to control output size

* For an input of size $H \times W$, the output size after convolution is:

$$
H_{out} = \frac{H_{in} - K + 2P}{S} + 1
$$

where $K$ is kernel size, $P$ is padding, and $S$ is stride.

* Why convolution works for images:
  - **Local patterns**: Kernels detect local features (edges, corners, textures)
  - **Parameter sharing**: Same kernel applied everywhere → fewer parameters
  - **Translation invariance**: Can detect a pattern anywhere in the image
  - **Hierarchical features**: Stack layers to detect simple → complex patterns

## Pooling Layers
* Pooling layers reduce the spatial dimensions of the feature maps, which helps:
  - Reduce computation and number of parameters
  - Provide some translation invariance (small shifts in input don't change output much)
  - Prevent overfitting by reducing the spatial resolution

* **Max Pooling**: Takes the maximum value from each window
  - Most commonly used pooling method
  - Example: 2x2 max pooling with stride 2 reduces each dimension by half

* **Average Pooling**: Takes the average value from each window
  - Sometimes used in the final layers of a network

## Fully Connected Layers
* After several convolutional and pooling layers, the feature maps are flattened into a 1D vector.
* This vector is then passed through one or more **fully connected (FC) layers** (also called dense layers).
* In FC layers, every neuron is connected to every neuron in the previous layer.
* **Purpose in CNNs**:
  - Combine features learned by convolutional layers
  - Perform the final classification or regression task
  - The last FC layer typically has the same number of neurons as output classes

## Avoiding the overfitting
* **Overfitting** occurs when a model learns the training data too well, including its noise and specific details, rather than learning general patterns.
* An overfitted model performs very well on training data but poorly on new, unseen data.
* To find overfitting, a part of the data (the **test data**) is not used for the training, and the model is checked with it.

* **Signs of overfitting**:
  - Training loss decreases but validation/test loss increases
  - Large gap between training accuracy and test accuracy

* **Common techniques to prevent overfitting**:
  - Use more training data
  - Data augmentation (for images: rotation, flipping, cropping)
  - Early stopping (stop training when validation loss starts increasing)
  - Regularization (L1, L2 regularization)
  - Dropout (explained below)
  - Reduce model complexity

## Dropout
* **Dropout** is a regularization technique that randomly "drops" (sets to zero) a fraction of neurons during training.
* During each training step, each neuron has a probability $p$ (typically 0.5) of being temporarily removed.
* This prevents neurons from co-adapting too much and forces the network to learn more robust features.

```{image} ../fig/dropout.png
:width: 60%
:align: center
```

* **Important**: During testing/inference, dropout is turned off and all neurons are used. To keep the expected output the same in training and inference, the outputs of the remaining neurons are multiplied by $1/(1-p)$ during training (this is what `nn.Dropout` in PyTorch does), so no scaling is needed at inference.

## Batch Normalization
* Batch normalization is a technique to improve training stability and speed by normalizing the inputs to each layer.

* **Why do we need it?**
  - During training, the distribution of each layer's inputs changes as the weights are updated
  - This makes training slower because each layer must constantly adapt to new distributions
  - Batch normalization keeps the input distribution stable

* **How it works (simple explanation)**:
  1. For each mini-batch, calculate the mean and variance of the activations
  2. Normalize the activations to have mean=0 and variance=1
  3. Scale and shift with learnable parameters $\gamma$ and $\beta$

* For a mini-batch of activations, it normalizes by:

\begin{gather*}
\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} \\
y_i = \gamma \hat{x}_i + \beta
\end{gather*}

where $\mu_B$ and $\sigma_B^2$ are the mean and variance of the mini-batch, and $\gamma$, $\beta$ are learnable parameters.

* **Example**: Imagine you have activations [100, 200, 150, 50] in a mini-batch
  - Mean $\mu_B$ = 125, Variance $\sigma_B^2$ = 3125
  - After normalization: [-0.45, 1.34, 0.45, -1.34] (approximately)
  - The network then learns optimal $\gamma$ and $\beta$ to scale/shift these values

* Benefits:
  - Allows higher learning rates
  - Reduces sensitivity to weight initialization
  - Acts as a form of regularization

## Exercise
1. Calculate the nine values (`?`) of the output in the figure of [Convolutional Layer](#convolutional-layer). Each value is the sum of the products of the kernel and the 3x3 part of the input under the kernel.
2. Calculate the output for the same input and kernel when the stride is 2. The kernel moves two cells at each step, so the output becomes 2x2.
3. Calculate the output size $H_{out}$ of the convolution in the following cases, with the formula in [Convolutional Layer](#convolutional-layer).
   * $H_{in} = 5$, $K = 3$, $S = 2$, $P = 0$ (the case of the exercise 2)
   * $H_{in} = 64$, $K = 4$, $S = 2$, $P = 1$. What is the size when this convolution is applied three times in a row?
4. When $K = 5$ and $S = 1$, what padding $P$ keeps the size ($H_{out} = H_{in}$)?

[answer](./answer.md#cnn)
