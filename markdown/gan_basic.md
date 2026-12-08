# Generative Adversarial Networks (GAN) - Basics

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

## Activation Functions

| Function | What it does | Used in |
|----------|--------------|---------|
| **ReLU** | Outputs 0 for negative, keeps positive | Hidden layers of Generator and Discriminator |
| **Sigmoid** | Squashes output to [0, 1] | Final layer of Generator and Discriminator |
| **LeakyReLU** | Like ReLU but allows small negatives | Discriminator in the advanced example |
| **Tanh** | Squashes output to [-1, 1] | Generator's final layer in the advanced example |

## Why These Choices?

- **Sigmoid for Generator output**: Pixel values of MNIST images are in [0, 1], so Generator must output the same range
- **Sigmoid for Discriminator output**: The output is the probability that the image is real (1) or fake (0)
- **Adam optimizer**: Adapts learning rate automatically, works well for GANs
- **BCELoss**: Binary Cross Entropy loss for real/fake classification. Since the Discriminator already applies Sigmoid, `BCELoss` is used (not `BCEWithLogitsLoss`, which includes Sigmoid inside)
- In the advanced example, images are normalized to [-1, 1], so Tanh is used for the Generator output instead


## GAN Training Overview
* Training a GAN involves alternating between two steps:

### 1. Train Discriminator
- Show real images → should output "real" (1)
- Show fake images from Generator → should output "fake" (0)
- Update Discriminator weights to improve classification

### 2. Train Generator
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

### Loss Function in GAN
* Both the Generator and the Discriminator use the **adversarial loss**, i.e. the binary cross entropy (BCE) loss for the real/fake classification.
* For image-to-image tasks, the L1 loss is also used for the Generator. This is explained in [the advanced page](./gan_advanced.md).


## Summary

### Structure of the script
* The script for generating the MNIST digits, [gan/mnist_gan.py](https://github.com/ishikawa-group/python-basic-tutorial/blob/main/gan/mnist_gan.py), has the following structure.
  1. **Define hyperparameters**: size of the random noise (`latent_dim = 64`), number of neurons in the hidden layers (`hidden_dim = 256`), batch size, number of epochs, and learning rate
  2. **Define Generator**: random noise (64) → hidden layers with ReLU → image (28x28 = 784 pixels) with Sigmoid
  3. **Define Discriminator**: image (784 pixels) → hidden layers with ReLU → one value with Sigmoid (probability of being real)
  4. **Initialize models and optimizers**: BCE loss, and Adam optimizer for each of the Generator and the Discriminator
  5. **Load MNIST dataset**: 60,000 images with pixel values in [0, 1], divided into batches
  6. **Training loop**: for each batch, train the Discriminator (real → 1, fake → 0), then train the Generator (make the Discriminator say 1 for the fake images)
  7. **Generate new images**: give random noise to the trained Generator

**Key points:**
- **Generator**: Transforms random noise into fake images
- **Discriminator**: Learns to distinguish real images from fake ones
- **Adversarial training**: D and G compete - as D gets better at detecting fakes, G gets better at creating them
- **Result**: After training, G can generate realistic digit images from any random noise input

### Running the script
* To run it in Google Colab, download the repository and execute the script in the `gan` directory. Do the following in a code cell.
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/gan
  %run mnist_gan.py
  ```
* The training is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
* The MNIST dataset is downloaded automatically to `gan/data` at the first run.
* After the training of 30 epochs, 16 generated images are displayed.
* On your own computer, do the following in the terminal.
  ```bash
  git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  cd python-basic-tutorial
  pip install -r requirements.txt
  cd gan
  python mnist_gan.py
  ```
