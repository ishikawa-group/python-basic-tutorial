# Generative Adversarial Networks (GAN) - Basics
* **Before this page**, read [Neural networks](./neural_network.md) and [PyTorch](./pytorch.md). This page uses the functions of PyTorch explained there (`nn.Module`, `DataLoader`, the optimizer, etc.).

## What is GAN?
* GAN (Generative Adversarial Network) is a type of neural network that can **generate new images**. Unlike normal neural networks that classify or predict, GANs create something new.
* GAN consists of two neural networks that compete against each other:

1. **Generator** - The "artist" that creates fake images
2. **Discriminator** - The "critic" that judges if an image is real or fake

* Think of it like a game:
  - The Generator tries to create images good enough to fool the Discriminator
  - The Discriminator tries to get better at catching fakes
  - As they compete, both improve - and the Generator learns to create realistic images.

```{image} ../fig/gan.png
:width: 60%
:align: center
```

## Example: MNIST Handwritten Digits
* A classic example of GAN is generating handwritten digit images. The MNIST dataset contains 60,000 images of 
handwritten digits (0-9).

```{image} ../fig/mnist.png
:width: 40%
:align: center
```

**How it works:**
1. The Generator starts with random noise (meaningless numbers)
2. It transforms the noise into a 28x28 pixel image
3. The Discriminator compares it with real MNIST images
4. Based on feedback, the Generator improves
5. After training, the Generator can create realistic digit images from any random input.

## Building the program step by step
* In this page, we make the GAN program **little by little**, in four steps.
* The script of each step can be executed by itself, so you can see what each part does before going to the next step.

| Step | Script | What is added | What you see |
|------|--------|---------------|--------------|
| 1 | `mnist_gan01.py` | Dataset | Real images of MNIST |
| 2 | `mnist_gan02.py` | Generator | Images made from random noise (before training) |
| 3 | `mnist_gan03.py` | Discriminator | Real/fake judgement (before training) |
| 4 | `mnist_gan04.py` | Training | Images generated after the training |

* The complete program (step 4) has the following seven parts. Each step fills in some of them.

```
1. Hyperparameters                  <- each step adds what it needs
2. Dataset                          <- Step 1
3. Generator                        <- Step 2
4. Discriminator                    <- Step 3
5. Loss function and optimizers     <- Step 4
6. Training loop                    <- Step 4
7. Generate images                  <- Step 4
```

* The scripts of steps 1-3 end with a short part named `Check`, which shows the result of that step. It is replaced in the next step.
* Each script is the previous one plus the new part, so only the new part is shown in this page. The whole scripts are in the [gan](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/gan) directory of the repository.
* The code shown in this page is a part of a script, so it does not work when only it is pasted into a code cell. Execute the whole script with `%run` as shown below.

### Preparation
* To run the scripts in Google Colab, download the repository and move to the `gan` directory. Do the following in a code cell.
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/gan
  ```
* When you have already downloaded the repository, move to the directory by `%cd /content/python-basic-tutorial/gan`.
* The training in step 4 is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
* The times written in this page were measured with a CPU of 4 cores. The CPU of Google Colab may be slower.
* The MNIST dataset is downloaded automatically to `gan/data` at the first run.
* On your own computer, do the following in the terminal, and execute the scripts like `python mnist_gan01.py`. The images are shown in a window; close the window to continue.
  ```bash
  git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  cd python-basic-tutorial
  pip install -r requirements.txt
  cd gan
  ```

## Step 1: Dataset
* First, we only load the MNIST dataset and look at the images.
* `transforms.ToTensor()` converts the images to tensors with pixel values in [0, 1].
* `transforms.Normalize((0.5,), (0.5,))` then converts the pixel values to [-1, 1] by (x - 0.5) / 0.5. This range is commonly used in GAN, and makes the training stable.
* `DataLoader` divides the 60,000 images into batches of `batch_size` images.

```{literalinclude} ../gan/mnist_gan01.py
:language: python
:start-at: "import torch"
:end-before: "def show_images"
```

* The libraries are imported at the top. In the following steps, the new imports are mentioned in the text.

* We also make a function to show 16 images, which is used in all the steps.

```{literalinclude} ../gan/mnist_gan01.py
:language: python
:pyobject: show_images
```

* You don't need to understand all the details of this function. The main points are:
  - `detach().cpu()`: takes the images out of the calculation of PyTorch and moves them to the CPU, so that matplotlib can use them.
  - `view(-1, 28, 28)`: changes the shape to images of 28x28 pixels. `-1` means "calculate this size automatically" (here, the number of images).
  - `plt.subplot(4, 4, i + 1)`: draws in the (i+1)-th place of a 4x4 grid.

* Then we take one batch from the dataloader and show it.
  - `next(iter(dataloader))` takes the first batch. Each batch has the images and the labels (which digit it is). The labels are not used in GAN, so they are received by `_`.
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
* Next, we add the Generator, which makes an image from random noise.
  - random noise (`latent_dim = 64`) → hidden layers with LeakyReLU → image (28x28 = 784 pixels) with Tanh
* `import torch.nn as nn` is added at the top.
* The hyperparameters for the networks are added. `device` is GPU (`"cuda"`) when it is available, and CPU otherwise.

```{literalinclude} ../gan/mnist_gan02.py
:language: python
:start-at: "# ----- 1. Hyperparameters -----"
:end-before: "# ----- 2. Dataset -----"
```

### Activation functions

| Function | What it does | Used in |
|----------|--------------|---------|
| **ReLU** | Outputs 0 for negative, keeps positive | Many neural networks (see [Neural networks](./neural_network.md)) |
| **LeakyReLU** | Like ReLU but allows small negatives | Hidden layers of Generator and Discriminator |
| **Tanh** | Squashes output to [-1, 1] | Final layer of Generator |
| **Sigmoid** | Squashes output to [0, 1] | Final layer of Discriminator |

- **Tanh for Generator output**: The images are normalized to [-1, 1], so Generator must output the same range
- **LeakyReLU for hidden layers**: ReLU outputs 0 for all negative inputs. LeakyReLU keeps a small slope for them (0.2 here), and is commonly used in GAN because it makes the training more stable

### Code

```{literalinclude} ../gan/mnist_gan02.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- Check"
```

* To check it, we give 16 random noises to the Generator, and show the real images and the generated images.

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
* Then we add the Discriminator, which judges if an image is real or fake.
  - image (784 pixels) → hidden layers with LeakyReLU → one value with Sigmoid
- **Sigmoid for Discriminator output**: The output is the probability that the image is real (1) or fake (0)

```{literalinclude} ../gan/mnist_gan03.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- Check"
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
* Now we have the Generator and the Discriminator. The last step is to train them.

### GAN Training Overview
* Training a GAN involves alternating between two steps:

#### 1. Train Discriminator
- Show real images → should output "real" (1)
- Show fake images from Generator → should output "fake" (0)
- Update Discriminator weights to improve classification

#### 2. Train Generator
- Generate fake images
- Try to fool Discriminator into saying "real"
- Update Generator weights to produce more realistic images

```
┌─────────────────────────────────────────────────────────┐
│                    Training Loop                         │
├─────────────────────────────────────────────────────────┤
│  For each batch:                                         │
│    1. Train Discriminator:                               │
│       - Real images → D → should be 1                    │
│       - Fake images → D → should be 0                    │
│                                                          │
│    2. Train Generator:                                   │
│       - Generate fake images                             │
│       - Fake images → D → want it to be 1                │
│       - Update G to fool D better                        │
└─────────────────────────────────────────────────────────┘
```

### Loss function and optimizers
* Both the Generator and the Discriminator use the **adversarial loss**, i.e. the binary cross entropy (BCE) loss for the real/fake classification.
* For image-to-image tasks, the L1 loss is also used for the Generator. This is explained in [the advanced page](./gan_advanced.md).
- **BCELoss**: Binary Cross Entropy loss for real/fake classification. Since the Discriminator already applies Sigmoid, `BCELoss` is used (not `BCEWithLogitsLoss`, which includes Sigmoid inside)
- **Adam optimizer**: Adapts learning rate automatically, works well for GANs. `betas=(0.5, 0.999)` is a setting commonly used for GANs (the default is `(0.9, 0.999)`)
* `import torch.optim as optim` is added at the top. `optim.Adam` is the same as `Adam` in the [PyTorch](./pytorch.md) page.
* Two hyperparameters for the training are added.

```{literalinclude} ../gan/mnist_gan04.py
:language: python
:start-at: "epochs = 30"
:end-at: "learning_rate = 2e-4"
```

* The loss function and the optimizers are made as follows. Each network has its own optimizer.
* To see the effect of the training, the images are generated from the same noise (`fixed_noise`) before and after the training.

```{literalinclude} ../gan/mnist_gan04.py
:language: python
:start-at: "# ----- 5. Loss function and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

### Training loop
* For each batch, the Discriminator is trained (Step A), then the Generator is trained (Step B).
* `batch_size_current` is the number of images in the batch. It is usually 64, but the last batch has only 32 images.
* In Step A, `fake_images.detach()` is used. It cuts the connection to the Generator, so `loss_d.backward()` does not calculate the gradients of the Generator (the Generator is trained in Step B).
* In Step B, the label for the fake images is 1 (real), because the Generator wants the Discriminator to say "real".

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
  Using device: cuda
  Epoch 1/30: loss_d = 0.598, loss_g = 2.537
  Epoch 2/30: loss_d = 0.474, loss_g = 2.302
  Epoch 3/30: loss_d = 0.363, loss_g = 3.356
  ...
  Epoch 29/30: loss_d = 0.878, loss_g = 2.506
  Epoch 30/30: loss_d = 0.833, loss_g = 1.051
  ```
* Unlike the usual neural networks, the losses do not simply decrease. The Generator and the Discriminator compete: when one becomes better, the loss of the other becomes larger.
* Also, the printed values are those of the last batch only, so they change a lot. Judge the training by the generated images, not by the losses.
* After the training of 30 epochs, the images generated from the same noise look like handwritten digits.

```{image} ../fig/mnist_gan_result.png
:width: 80%
:align: center
```

## Summary

**Key points:**
- **Generator**: Transforms random noise into fake images
- **Discriminator**: Learns to distinguish real images from fake ones
- **Adversarial training**: D and G compete - as D gets better at detecting fakes, G gets better at creating them
- **Result**: After training, G can generate realistic digit images from any random noise input

### Things to try
* Change `epochs` in `mnist_gan04.py` (e.g. 1, 5, 30) and compare the generated images.
* Change `latent_dim` or `hidden_dim` and see how the images change.
