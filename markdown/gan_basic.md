# Generative Adversarial Networks (GAN) - Basics
* **Before this page**, read [Neural networks](./neural_network.md) and [PyTorch](./pytorch.md). This page uses the functions of PyTorch explained there (`nn.Module`, `DataLoader`, the optimizer, etc.).

## What is GAN?
* GAN (Generative Adversarial Network) is a type of neural network that can **generate new images**. Unlike normal neural networks that classify or predict, GANs create something new.
* GAN consists of two neural networks that compete against each other:

1. **Generator**: it is the "artist" that creates fake images.
2. **Discriminator**: it is the "critic" that judges if an image is real or fake.

* It is like a game between the two.
  - The Generator tries to create images that are good enough to fool the Discriminator.
  - The Discriminator tries to become better at finding the fake images.
  - As they compete, both become better, and the Generator learns to create realistic images.

```{image} ../fig/gan.png
:width: 60%
:align: center
```

## Example: MNIST Handwritten Digits
* A well-known example of GAN is the generation of handwritten digit images. The MNIST dataset contains 60,000 images of 
handwritten digits (0-9).

```{image} ../fig/mnist.png
:width: 40%
:align: center
```

**How it works:**
1. The Generator makes a 28x28 image from random noise (meaningless numbers).
2. The Discriminator judges whether each image is a real MNIST image or made by the Generator.
3. Both are trained in turn. After training, the Generator makes digit-like images from any random noise.

## Building the program step by step
* In this page, we make the GAN program **little by little**.
* First, only the flow of the program is written, as comments (`mnist_gan00.py`). Such a program is called a **skeleton**. It has seven parts. Nothing happens when it is executed, because it has no code yet.

```{literalinclude} ../gan/mnist_gan00.py
:language: python
```

* Then the code is added below the comments of the skeleton, in four steps. The parts that are not written yet stay as comments.

| Step | Script | Parts that are written | What you see |
|------|--------|------------------------|--------------|
| 0 | `mnist_gan00.py` | None (skeleton) | Nothing |
| 1 | `mnist_gan01.py` | 1 and 2 (dataset) | Real images of MNIST |
| 2 | `mnist_gan02.py` | 3 (Generator) | Images made from random noise (before training) |
| 3 | `mnist_gan03.py` | 4 (Discriminator) | Real/fake judgement (before training) |
| 4 | `mnist_gan04.py` | 5, 6, and 7 (training) | Images generated after the training |

* The hyperparameters (part 1) are added in each step, when they are needed.
* In steps 1-3, a part named `Check` is written at the end of the script, to see the result of the step. It is replaced in the next step.

### Preparation
* The training in step 4 is much faster with GPU. In Google Colab, choose the GPU runtime **first** (see [Environment setup](./setup.md)). Changing the runtime later deletes the downloaded files.
* Then execute the scripts in the [gan](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/gan) directory (see [Running the scripts](./pytorch.md#running-the-scripts-of-the-following-pages)). In Google Colab:
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/gan
  ```
* The MNIST dataset is downloaded automatically to `gan/data` at the first run.
* Your printed values and images can be different from this page.

## Step 1: Dataset
* First, we write the parts `1. Hyperparameters` and `2. Dataset` of the skeleton: we only load the MNIST dataset and look at the images.
* `transforms.ToTensor()` converts the images to tensors with pixel values in [0, 1].
* `transforms.Normalize((0.5,), (0.5,))` then converts the pixel values to [-1, 1] by (x - 0.5) / 0.5. This range is commonly used in GAN, and makes the training stable.
* `train_loader` (a `DataLoader`) divides the 60,000 images into batches of `batch_size` images.

```{literalinclude} ../gan/mnist_gan01.py
:language: python
:start-at: "import torch"
:end-before: "# show_images:"
```

* The libraries are imported at the top. In the following steps, the new imports are mentioned in the text.

* We also make a function to show 16 images, which is used in all the steps.

```{literalinclude} ../gan/mnist_gan01.py
:language: python
:start-at: "# show_images:"
:end-before: "# ----- 3. Generator -----"
```

* You don't need to understand all the details of this function. The main points are:
  - `detach().cpu()`: takes the images out of the calculation of PyTorch and moves them to the CPU, so that matplotlib can use them.
  - `view(-1, 28, 28)`: changes the shape to images of 28x28 pixels. `-1` means "calculate this size automatically" (here, the number of images).
  - `plt.subplot(4, 4, i + 1)`: draws in the (i+1)-th place of a 4x4 grid.

* The parts 3-7 are still only the comments of the skeleton. After them, the `Check` part is written: we take one batch from `train_loader` and show it.
  - `next(iter(train_loader))` takes the first batch. Each batch has the images and the labels (which digit it is). The labels are not used in GAN, so they are received by `_`.
  - `.item()` converts a tensor of one value to a Python number.

```{literalinclude} ../gan/mnist_gan01.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run mnist_gan01.py
  ```
* The following is printed, and 16 real images are shown.
  ```
  Shape of one batch: torch.Size([64, 1, 28, 28])
  Range of the pixel values: -1.0 to 1.0
  ```
  - One batch has 64 images. Each image has 1 channel (gray scale) and 28x28 pixels.

## Step 2: Generator
* Next, we write the part `3. Generator`, which makes an image from random noise.
  - random noise (`latent_dim = 64`) → hidden layers with LeakyReLU → image (28x28 = 784 pixels) with Tanh
* `from torch import nn` is added at the top (as in the [PyTorch](./pytorch.md) page).
* The hyperparameters for the networks are added. `device` is GPU (`"cuda"`) when it is available, and CPU otherwise.

```{literalinclude} ../gan/mnist_gan02.py
:language: python
:start-at: "# ----- 1. Hyperparameters -----"
:end-before: "# ----- 2. Dataset -----"
```

* Two activation functions are used (see also the table in [PyTorch](./pytorch.md#activation-functions)):
  - **LeakyReLU** in the hidden layers: like ReLU, but keeps a small slope (0.2 here) for negative inputs. It is commonly used in GAN because it makes the training more stable.
  - **Tanh** in the last layer: outputs values in [-1, 1], the same range as the normalized real images.

```{literalinclude} ../gan/mnist_gan02.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- 4. Discriminator -----"
```

* To check it, the `Check` part is replaced: we give 16 random noises to the Generator and show the generated images.

```{literalinclude} ../gan/mnist_gan02.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run mnist_gan02.py
  ```
* The following is printed (`cuda` means GPU).
  ```
  Using device: cuda
  Shape of the noise: torch.Size([16, 64])
  Shape of the generated images: torch.Size([16, 784])
  ```
  - The Generator converts each noise of 64 numbers to an image of 784 pixels.
* The Generator is **not trained yet**, so the generated images are just noise.

## Step 3: Discriminator
* Then we write the part `4. Discriminator`, which judges if an image is real or fake.
  - image (784 pixels) → hidden layers with LeakyReLU → one value with Sigmoid
  - **Sigmoid** in the last layer: the output is in [0, 1], the probability that the image is real.

```{literalinclude} ../gan/mnist_gan03.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- 5. Loss function and optimizers -----"
```

* To check it, we give one batch of real images, and fake images made by the Generator, to the Discriminator.
* The Discriminator takes each image as 784 numbers in a row, so the real images are reshaped with `view` ([64, 1, 28, 28] → [64, 784]).

```{literalinclude} ../gan/mnist_gan03.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run mnist_gan03.py
  ```
* The following is printed (the values change every time).
  ```
  Using device: cuda
  Shape of the output: torch.Size([64, 1])
  Output for the real images (average): 0.519
  Output for the fake images (average): 0.514
  ```
  - The Discriminator gives one value for each image.
* The Discriminator is **not trained yet**, so the outputs are about 0.5 for both: it cannot distinguish the real and fake images.

## Step 4: Training
* Now we have the Generator and the Discriminator. The last step is to train them: we write the remaining parts 5, 6, and 7, and the `Check` part is removed.

### How the training works
* For each batch, the Discriminator (D) and the Generator (G) are trained in turn:
  - **Train the Discriminator.** Real images → D should output 1 (real). Fake images from G → D should output 0 (fake).
  - **Train the Generator.** Fake images → D. G is updated so that D outputs 1 (real) for them. In this way, G learns to fool D.
* These two parts are repeated for all the batches, and the whole dataset is used many times (epochs).

### Loss function and optimizers
* The loss is the binary cross entropy (BCE) of the real/fake judgement (see [Neural networks](./neural_network.md)). In GAN it is called the **adversarial loss**. The Discriminator already ends with Sigmoid, so `nn.BCELoss` is used.
* Each network has its own **Adam** optimizer. `betas=(0.5, 0.999)` is a setting commonly used for GAN (the default is `(0.9, 0.999)`).
* `from torch.optim import Adam` is added at the top, and two hyperparameters for the training are added.

```{literalinclude} ../gan/mnist_gan04.py
:language: python
:start-at: "epochs = 30"
:end-at: "learning_rate = 2e-4"
```

* To see the effect of the training, the images are generated from the same noise (`fixed_noise`) before and after the training.

```{literalinclude} ../gan/mnist_gan04.py
:language: python
:start-at: "# ----- 5. Loss function and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

### Training loop
* For each batch, the real images are reshaped as in step 3, and the same number of fake images is made from random noise (`len(real_images)` is 64, but 32 in the last batch).
* `torch.ones_like(pred_real)` makes 1s with the same shape as `pred_real` ([64, 1]): the labels "real". `torch.zeros_like` makes 0s: the labels "fake".
* When the Discriminator is trained, `fake_images.detach()` is used. It cuts the connection to the Generator, so `loss_d.backward()` does not calculate the gradients of the Generator.
* When the Generator is trained, the same fake images are given to the Discriminator again (without `detach()`), and the label is 1 (real), because the Generator wants the Discriminator to say "real".

```{literalinclude} ../gan/mnist_gan04.py
:language: python
:start-at: "# ----- 6. Training loop -----"
```

* Execute the script. It takes about 5 minutes with CPU.
  ```
  %run mnist_gan04.py
  ```
* The losses are printed after each epoch (the values change every time).
  ```
  Using device: cpu
  Epoch 1/30: loss_d = 0.643, loss_g = 1.789
  Epoch 2/30: loss_d = 0.481, loss_g = 2.955
  Epoch 3/30: loss_d = 0.427, loss_g = 2.240
  ...
  Epoch 29/30: loss_d = 1.325, loss_g = 0.646
  Epoch 30/30: loss_d = 0.921, loss_g = 2.437
  ```
* Unlike the usual neural networks, the losses do not simply decrease. The Generator and the Discriminator compete: when one becomes better, the loss of the other becomes larger.
* Also, the printed values are those of the last batch only, so they change a lot. Judge the training by the generated images, not by the losses.
* After the training of 30 epochs, most of the images generated from the same noise look like handwritten digits (some are still unclear).

```{image} ../fig/mnist_gan_result.png
:width: 80%
:align: center
```

## Summary

**Key points:**
* **Generator**: random noise (64 numbers) → image (784 pixels), Tanh at the end.
* **Discriminator**: image → probability of "real", Sigmoid at the end.
* **Training**: for each batch, first D is trained with the labels 1 (real) and 0 (fake). Then G is trained with the label 1 for its fake images, so that G learns to fool D.
* `fake_images.detach()` is used when D is trained, so that the gradients of G are not calculated there.

### Things to try
* Change `epochs` in `mnist_gan04.py` (e.g. 1, 5, 30) and compare the generated images.
* Change `latent_dim` or `hidden_dim` and see how the images change.
