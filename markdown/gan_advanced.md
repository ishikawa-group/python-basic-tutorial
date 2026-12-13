# GAN advanced topics
* Here some advanced topics about the GAN are explained. Read [the GAN basics page](./gan_basic.md) first.
* As an example, we use the GAN that colorizes grayscale images of anime faces.
* Compared with the GAN in [the GAN basics page](./gan_basic.md), the input and the output are different:
  - The Generator makes a color image **from a grayscale image**, not from random noise. This kind of task is called the *image-to-image* task.
  - The Discriminator looks at **the pair** of a grayscale image and a color image, and judges if the color image is real or made by the Generator.

## Building the program step by step
* As in the GAN basics page, we make the program **little by little**, in seven steps.
* The script of each step can be executed by itself, so you can see what each part does before going to the next step.

| Step | Script | What is added or changed | What you see |
|------|--------|--------------------------|--------------|
| 1 | `coloring01.py` | Dataset | Pairs of grayscale and color images |
| 2 | `coloring02.py` | Generator (simple) | Images colorized before training |
| 3 | `coloring03.py` | Discriminator (simple) | Real/fake judgement (before training) |
| 4 | `coloring04.py` | Training | Images colorized after the training |
| 5 | `coloring05.py` | L1 loss (in the loss) | More natural colors |
| 6 | `coloring06.py` | U-Net (in the Generator) | Sharper images, different colors for each image |
| 7 | `coloring07.py` | PatchGAN (in the Discriminator) | More vivid colors |

* The program has the following seven parts, the same as in the GAN basics page.

```
1. Hyperparameters                  <- each step adds what it needs
2. Dataset                          <- Step 1
3. Generator                        <- Step 2 (simple), replaced in Step 6 (U-Net)
4. Discriminator                    <- Step 3 (simple), replaced in Step 7 (PatchGAN)
5. Loss functions and optimizers    <- Step 4, L1 loss is added in Step 5
6. Training loop                    <- Step 4, L1 loss is added in Step 5
7. Colorize the test images         <- Step 4
```

* In steps 1-4, we make a complete program with simple networks. It already colorizes images, but not well.
* In steps 5-7, **one part is improved in each step**, so you can see the effect of each technique.
* The scripts of steps 1-3 end with a short part named `Check`, which shows the result of that step. It is replaced in the next step.
* Only the new part of each script is shown in this page. The whole scripts are in the [gan](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/gan) directory of the repository.
* The code from the scripts does not work when only it is pasted into a code cell. Execute the whole script with `%run` as shown below. (The small examples, such as that of `Conv2d`, can be executed by themselves.)

### Preparation
* The images in `gan/data/HFAF-small` are used. This is a subset of the [HFAF dataset](https://github.com/VickkiMars/HFAF-dataset), made with `data/download_hfaf.py` and `data/hfaf_subset.py`.
* To run the scripts in Google Colab, execute them in the `gan` directory (see [the GAN basics page](./gan_basic.md) for downloading the repository and moving to the `gan` directory).
  ```
  %run coloring01.py
  ```
* The training in steps 4-7 is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
* The times written in this page were measured with a CPU of 4 cores. The CPU of Google Colab may be slower.
* On your own computer, do the following in the terminal. The images are shown in a window; close the window to continue.
  ```bash
  cd python-basic-tutorial/gan
  python coloring01.py
  ```

## Step 1: Dataset
* First, we only prepare the dataset: pairs of a grayscale image (input of the Generator) and a color image (the answer).
* Both are made from the same image file. The images are resized to 64x64 pixels, and the pixel values are converted to [-1, 1] as in the GAN basics page.
* A color image has 3 channels (red, green, blue), and a grayscale image has 1 channel.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "import os"
:end-before: "class ColoringDataset"
```

* To use our own images, we make a class that inherits `Dataset` of PyTorch. It needs two methods: `__len__` returns the number of data, and `__getitem__` returns the data of the given index.

```{literalinclude} ../gan/coloring01.py
:language: python
:pyobject: ColoringDataset
```

### Train-Test Split
* The images are split into two parts with `random_split` of PyTorch:

| Dataset | Purpose | Ratio |
|---------|---------|-------|
| **Training set** | Used to train the model (update weights) | 80% |
| **Test set** | Used to evaluate performance on unseen data | 20% |

* **Prevent overfitting**: If we evaluate on the same data we trained on, the model might just "memorize" the training data instead of learning general patterns.
* **Measure generalization**: The test set simulates real-world usage where the model sees new, unseen data.
* The colorized images displayed after the training are those of the test set.
* `generator=torch.Generator().manual_seed(42)` fixes the random split, so that it is the same every time. `torch.Generator` here makes random numbers; it is not the Generator of GAN.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "dataset = ColoringDataset"
:end-before: "def show_images"
```

### Showing the images
* We also make a function to show the images, which is used in all the steps. Each batch of images is shown in one row.
  - You don't need to understand the details. It converts the pixel values from [-1, 1] to [0, 1], arranges the images in a grid (`make_grid`), and changes the shape from [Channels, Height, Width] to [Height, Width, Channels] (`permute`), which matplotlib needs.

```{literalinclude} ../gan/coloring01.py
:language: python
:pyobject: show_images
```

* To check the dataset, we print the number of images and the shapes of one batch, and show the images.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run coloring01.py
  ```
* The following is printed (`cuda` is printed instead of `cpu` when GPU is used), and the grayscale images and the color images are shown.

```
Using device: cpu
Number of images: 5085 (training), 1271 (test)
Shape of the grayscale images: torch.Size([16, 1, 64, 64])
Shape of the color images: torch.Size([16, 3, 64, 64])
Range of the pixel values: -1.0 to 1.0
```

* One batch has 16 images. The shape is [Batch, Channels, Height, Width].

## Step 2: Generator
* Next, we add the Generator, which makes a color image (3 channels) from a grayscale image (1 channel).
* In the GAN basics page, the images were treated as 784 numbers in a row. Here we use the **convolution**, which is suitable for images.
* `import torch.nn as nn` is added at the top.
* We start from a very simple Generator with only two layers:
  - **Encoder**: `Conv2d` makes the image smaller (64x64 → 32x32)
  - **Decoder**: `ConvTranspose2d` makes it larger again (32x32 → 64x64)

### Conv2d in PyTorch
* The convolution is explained in [Neural network](./neural_network.md). In PyTorch, `nn.Conv2d` applies 2D convolution to images:

```python
import torch
from torch import nn

# Create a Conv2d layer
conv = nn.Conv2d(
    in_channels=3,    # Input channels (e.g., RGB=3)
    out_channels=16,  # Number of filters (output channels)
    kernel_size=3,    # Size of the filter (3x3)
    stride=1,         # Step size when sliding
    padding=1,        # Zero-padding around input
)

# Example: process an RGB image
x = torch.randn(1, 3, 64, 64)  # [Batch, Channels, Height, Width]
y = conv(x)
print("input:", x.shape)   # torch.Size([1, 3, 64, 64])
print("output:", y.shape)  # torch.Size([1, 16, 64, 64])
```

#### Common Patterns

**Same size** (stride=1, padding matches kernel):
```python
nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)  # 64x64 → 64x64
```

**Half size** (stride=2 for downsampling):
```python
nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1)  # 64x64 → 32x32
```

### Transposed Convolution (Deconvolution)
* Standard convolution often reduces spatial dimensions.
* *Transposed convolution* increases spatial dimensions.
* This is essential for image generation, where we upsample from a small feature map to a full-size image.

#### What is it (in plain words)?
* `Conv2d` takes an image/feature-map and usually makes it **smaller** (downsampling).
* `ConvTranspose2d` does the opposite: it makes a feature-map **bigger** (upsampling).
* It is not a true "inverse" of convolution (so "deconvolution" is a confusing nickname).

#### Why the Generator uses it
* In this page, the Generator first makes the image smaller with `Conv2d`, and then makes it larger again with `ConvTranspose2d` (64x64 → 32x32 → 64x64 in step 2).
* `ConvTranspose2d` learns how to make it larger (not just copying pixels).

#### Primitive example (just shapes)
* This example shows a common GAN setting: `kernel_size=4, stride=2, padding=1` doubles H and W.

```python
import torch
from torch import nn

# Batch=1, Channels=16, Height=8, Width=8
x = torch.randn(1, 16, 8, 8)

up = nn.ConvTranspose2d(
    in_channels=16,
    out_channels=8,
    kernel_size=4,
    stride=2,
    padding=1,
)

y = up(x)
print("input:", x.shape)   # torch.Size([1, 16, 8, 8])
print("output:", y.shape)  # torch.Size([1, 8, 16, 16])
```

### Code

```{literalinclude} ../gan/coloring02.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- Check"
```

* To check it, we give the grayscale images of the test set to the Generator.

```{literalinclude} ../gan/coloring02.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run coloring02.py
  ```
* The following is printed.

```
Using device: cpu
Shape of the input (grayscale): torch.Size([16, 1, 64, 64])
Shape of the output (colorized): torch.Size([16, 3, 64, 64])
```

* The Generator converts the images of 1 channel to the images of 3 channels of the same size.
* The Generator is **not trained yet**, so the output images (middle row) have meaningless colors.

## Step 3: Discriminator
* Then we add the Discriminator.
* It takes **two images**: the grayscale image and the color image. They are put together with `torch.cat` to make an image of 4 channels (1 + 3).
  - By looking at both, the Discriminator can judge if the colors are suitable *for that grayscale image*. This is called the *conditional GAN*.
* The rest is the same as the Discriminator in the GAN basics page: the image is flattened to numbers in a row (`nn.Flatten`), and passed to the fully connected layers.

```{literalinclude} ../gan/coloring03.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- Check"
```

* To check it, we give the pairs with the real color images, and the pairs with the images made by the Generator.

```{literalinclude} ../gan/coloring03.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run coloring03.py
  ```
* The following is printed (the values change every time).

```
Using device: cpu
Shape of the output: torch.Size([16, 1])
Output for the real images (average): 0.497
Output for the fake images (average): 0.500
```

* The Discriminator is **not trained yet**, so the outputs are about 0.5 for both.

## Step 4: Training
* Now we train the two networks. With this step, the program has all the seven parts.

### BCE Loss (Adversarial Loss)

BCE (Binary Cross Entropy) loss measures how far the output of the Discriminator (the probability of "real") is from the label (1: real, 0: fake):

```python
import torch
from torch import nn

bce_loss = nn.BCELoss()
prediction = torch.tensor([0.9, 0.2])  # outputs of the Discriminator
target = torch.tensor([1.0, 0.0])      # labels: 1 (real), 0 (fake)
# The loss is small when the prediction is close to the label
print(bce_loss(prediction, target))    # tensor(0.1643)
```

- **Purpose**: Make the output look realistic
- **Used for**: Both Generator and Discriminator

### Code
* `import torch.optim as optim` is added at the top.
* Two hyperparameters for the training are added.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "epochs = 10"
:end-at: "learning_rate = 2e-4"
```

* The loss function and the optimizers are the same as in the GAN basics page.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 5. Loss functions and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

* The training loop is also similar: for each batch, the Discriminator is trained (Step A), then the Generator is trained (Step B).
  - The input of the Generator is the grayscale image, not random noise.
  - The Discriminator takes the grayscale image together with the color image.
  - `torch.ones_like(pred_real)` makes the labels of 1 with the same shape as the output of the Discriminator.
  - The loss of the Discriminator is the average of the losses for the real and fake images (divided by 2).
  - In Step B, the fake images made in Step A are used again. (In the GAN basics page, new fake images were made. Both ways work.)

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 6. Training loop -----"
:end-before: "# ----- 7. Colorize the test images -----"
```

* After the training, the grayscale images of the test set are colorized. These images were not used for the training.
  - `generator.eval()` switches the Generator to the evaluation mode (see [PyTorch](./pytorch.md)). It matters from step 6, where the Generator has the batch normalization.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 7. Colorize the test images -----"
```

* Execute the script. It takes about 3 minutes with CPU.
  ```
  %run coloring04.py
  ```
* The losses are printed after each epoch (the values change every time).

```
Using device: cpu
Epoch 1/10: loss_d = 0.168, loss_g = 4.632
Epoch 2/10: loss_d = 0.021, loss_g = 4.822
Epoch 3/10: loss_d = 0.088, loss_g = 3.633
Epoch 4/10: loss_d = 0.339, loss_g = 4.308
Epoch 5/10: loss_d = 0.152, loss_g = 2.743
Epoch 6/10: loss_d = 0.069, loss_g = 3.756
Epoch 7/10: loss_d = 0.123, loss_g = 4.739
Epoch 8/10: loss_d = 0.212, loss_g = 4.692
Epoch 9/10: loss_d = 0.168, loss_g = 4.195
Epoch 10/10: loss_d = 0.385, loss_g = 5.391
```

* As in the GAN basics page, the losses do not simply decrease, because the two networks compete. Judge the training by the images.
* After the training, the grayscale inputs (top), colorized images (middle), and original images (bottom) are shown.

```{image} ../fig/coloring_step4.png
:width: 100%
:align: center
```

* The images are colorized, but the colors are wrong: in this run all the images became pink or red, and fine noise-like patterns appear. (The result is different every time.)
* With the BCE loss only, the Generator is only told to fool the Discriminator. Nothing tells it to make the colors close to those of the original image.
* Now we have a complete program. In the following steps, we improve it one part at a time.

## Step 5: L1 loss
* In this step, the **L1 loss** is added to the loss of the Generator, to make the colors close to those of the original images.
* GANs use different loss functions for different purposes
* Understanding when to use each is key to training GANs effectively

### L1 Loss (Reconstruction Loss)

L1 loss measures pixel-wise difference between generated and target images:

```python
import torch
from torch import nn

l1_loss = nn.L1Loss()
fake = torch.tensor([0.5, 0.0, -0.5])  # pixel values of the generated image
real = torch.tensor([0.4, 0.2, -0.5])  # pixel values of the original image
print(l1_loss(fake, real))             # tensor(0.1000) = (0.1 + 0.2 + 0.0) / 3
```

- **Purpose**: Make the output look like the target
- **Used for**: Generator (reconstruction quality)

### Comparison

| Aspect | L1 Loss | BCE Loss |
|--------|---------|----------|
| **What it measures** | Pixel difference | Real vs Fake probability |
| **Formula** | mean(\|fake - real\|) | -[y·log(p) + (1-y)·log(1-p)] |
| **Used by** | Generator only | Generator + Discriminator |
| **Encourages** | Similarity to target | Fooling the discriminator |
| **Without it** | Wrong colors/structure | Blurry, unrealistic output |

### Why Use Both?

- **BCE alone**: Generator might create realistic but wrong images
- **L1 alone**: Generator creates correct but blurry images
- **Combined**: Correct AND realistic images

### Code
* The weight of the L1 loss is added to the hyperparameters. The L1 loss is multiplied by this value, because it is much smaller than the BCE loss.

```{literalinclude} ../gan/coloring05.py
:language: python
:start-at: "lambda_l1 = 100"
:end-at: "lambda_l1 = 100"
```

* The L1 loss is added to the loss functions.

```{literalinclude} ../gan/coloring05.py
:language: python
:start-at: "# ----- 5. Loss functions and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

* In the training loop, only Step B is changed: the Generator uses both losses. The Discriminator uses only the BCE loss as before.

```{literalinclude} ../gan/coloring05.py
:language: python
:start-at: "        # --- Step B: train the Generator ---"
:end-at: "        optimizer_g.step()"
:dedent: 8
```

* The other parts are the same as step 4. Execute the script.
  ```
  %run coloring05.py
  ```
* The following is printed.

```
Using device: cpu
Epoch 1/10: loss_d = 0.068, loss_g = 20.701
Epoch 2/10: loss_d = 0.049, loss_g = 20.249
Epoch 3/10: loss_d = 0.066, loss_g = 18.740
Epoch 4/10: loss_d = 0.122, loss_g = 15.479
Epoch 5/10: loss_d = 0.152, loss_g = 18.067
Epoch 6/10: loss_d = 0.091, loss_g = 17.405
Epoch 7/10: loss_d = 0.042, loss_g = 18.350
Epoch 8/10: loss_d = 0.075, loss_g = 16.642
Epoch 9/10: loss_d = 0.285, loss_g = 16.308
Epoch 10/10: loss_d = 0.138, loss_g = 17.648
```

```{image} ../fig/coloring_step5.png
:width: 100%
:align: center
```

* `loss_g` is larger than that of step 4, because the L1 loss multiplied by 100 is added.
* The colors become natural colors of skin and hair, so the L1 loss works.
* However, all the images are colorized with similar brownish colors, and the images are a little rough. The Generator has only two layers and each output pixel is made from a small area of the input, so it cannot know which part of the face it is coloring.

## Step 6: U-Net
* In this step, the Generator is replaced with the **U-Net**, which is a popular neural network architecture for image-to-image tasks.

### Encoder-Decoder Structure

* U-Net has a U-shaped structure with two parts:

**Encoder (downsampling):**
- Shrinks the image step by step: e.g., 64x64 → 32x32 → 16x16 → 8x8
- Each step extracts higher-level features
- Captures "what" is in the image (shapes, objects)

**Decoder (upsampling):**
- Expands the image back: 8x8 → 16x16 → 32x32 → 64x64
- Each step reconstructs spatial details
- Reconstructs "where" things are

```
Input (64x64)                                  Output (64x64)
   │                                                ▲
   ▼                                                │
┌─────┐                                          ┌─────┐
│32x32│─────────────────────────────────────────▶│32x32│  Skip Connection
└──┬──┘                                          └──▲──┘
   │                                                │
   ▼                                                │
┌─────┐                                          ┌─────┐
│16x16│─────────────────────────────────────────▶│16x16│  Skip Connection
└──┬──┘                                          └──▲──┘
   │                                                │
   ▼                                                │
┌─────┐              Bottleneck                     │
│ 8x8 │─────────────────────────────────────────────┘
└─────┘

   ◀─── Encoder (shrink) ───▶  ◀─── Decoder (expand) ───▶
```

### Skip Connections

* The horizontal arrows in the diagram are **skip connections**. This is what makes U-Net special.

**The Problem without Skip Connections:**
- When the image shrinks to 8x8, fine details (edges, textures) are lost
- The decoder has to "guess" these details when expanding back
- Result: blurry output images

**The Solution with Skip Connections:**
- Copy the encoder's output directly to the decoder at each level
- The decoder receives both:
  - High-level features from below (what to draw)
  - Original details from the encoder (how to draw it)
- Result: sharp output images with preserved details!

### Why U-Net Works Well for Image-to-Image Tasks

1. **Preserves Structure**: Skip connections keep the original edges and shapes
2. **Learns Transformation**: The bottleneck learns how to transform features
3. **Sharp Output**: Fine details from encoder help decoder create crisp results

### Code
* The `3. Generator` part is replaced with the following. The skip connections are made with `torch.cat`, which puts the output of the decoder and the output of the encoder together along the channels.
* `nn.BatchNorm2d` is the batch normalization (see [Neural networks](./neural_network.md)), which makes the training of the deep network stable.

```{literalinclude} ../gan/coloring06.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- 4. Discriminator -----"
```

* The other parts are the same as step 5. Execute the script. It takes about 10 minutes with CPU.
  ```
  %run coloring06.py
  ```
* The following is printed.

```
Using device: cpu
Epoch 1/10: loss_d = 0.418, loss_g = 13.898
Epoch 2/10: loss_d = 0.722, loss_g = 11.778
Epoch 3/10: loss_d = 0.388, loss_g = 13.509
Epoch 4/10: loss_d = 0.358, loss_g = 13.570
Epoch 5/10: loss_d = 0.546, loss_g = 13.123
Epoch 6/10: loss_d = 0.535, loss_g = 13.725
Epoch 7/10: loss_d = 0.456, loss_g = 12.374
Epoch 8/10: loss_d = 0.631, loss_g = 11.310
Epoch 9/10: loss_d = 0.420, loss_g = 10.709
Epoch 10/10: loss_d = 0.410, loss_g = 12.375
```

```{image} ../fig/coloring_step6.png
:width: 100%
:align: center
```

* The images become sharper, and the colors are different for each image and each part: blond, brown, and black hair, and the skin with a natural color.
* However, the colors are still plain. For example, the eyes are hardly colored, and the red or purple hair of the original images becomes brown. When the answer is not clear from the grayscale image, a "safe" color near the average makes the L1 loss small.

## Step 7: PatchGAN
* In the last step, the Discriminator is replaced with the **PatchGAN**.
* PatchGAN is a discriminator architecture commonly used in image-to-image GANs like pix2pix.
* Instead of outputting a single "real/fake" score, it outputs a grid of scores.

### Standard Discriminator vs PatchGAN

**Standard Discriminator**
- Flattens the entire image into a 1D vector
- Outputs a single scalar: "Is this image real or fake?"
- Problem: Looks at the whole image at once, may miss local details

**PatchGAN Discriminator**
- Uses only convolutional layers (no flattening)
- Outputs a grid (e.g., 4x4) of real/fake scores
- Each cell in the grid judges a local "patch" of the input image

```
Input Image (64x64)          PatchGAN Output (4x4)
┌────────────────────┐       ┌─────┬─────┬─────┬─────┐
│                    │       │0.80 │0.90 │0.70 │0.85 │
│    Full Image      │  ──▶  ├─────┼─────┼─────┼─────┤
│                    │       │0.75 │0.95 │0.88 │0.82 │
│                    │       ├─────┼─────┼─────┼─────┤
│                    │       │0.92 │0.78 │0.91 │0.86 │
│                    │       ├─────┼─────┼─────┼─────┤
│                    │       │0.83 │0.87 │0.79 │0.90 │
└────────────────────┘       └─────┴─────┴─────┴─────┘
                        Each cell judges a part (patch) of the image
```

### Why PatchGAN Works Well

1. **Focuses on Local Texture**: Each patch judges local details like edges and textures
2. **Fewer Parameters**: No huge fully-connected layers needed
3. **Works on Any Image Size**: Convolutional-only architecture is flexible
4. **Better for Style/Texture**: Particularly good at enforcing realistic textures

### Code
* The `4. Discriminator` part is replaced with the following. It has only the convolutional layers, and the output is a 4x4 grid for each image.

```{literalinclude} ../gan/coloring07.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- 5. Loss functions and optimizers -----"
```

* The training loop is not changed at all, because the labels are made with `torch.ones_like` and `torch.zeros_like`:
  - The loss function (BCELoss) works the same way
  - `torch.ones_like(pred_fake)` creates a grid of 1s (all patches should be "real")
  - `torch.zeros_like(pred_fake)` creates a grid of 0s (all patches should be "fake")
* Execute the script. It takes about 10 minutes with CPU.
  ```
  %run coloring07.py
  ```
* The following is printed.

```
Using device: cpu
Epoch 1/10: loss_d = 0.271, loss_g = 14.025
Epoch 2/10: loss_d = 0.492, loss_g = 14.987
Epoch 3/10: loss_d = 0.156, loss_g = 16.813
Epoch 4/10: loss_d = 0.529, loss_g = 16.282
Epoch 5/10: loss_d = 0.074, loss_g = 16.783
Epoch 6/10: loss_d = 0.454, loss_g = 18.990
Epoch 7/10: loss_d = 0.060, loss_g = 15.379
Epoch 8/10: loss_d = 0.044, loss_g = 16.646
Epoch 9/10: loss_d = 0.209, loss_g = 15.557
Epoch 10/10: loss_d = 0.019, loss_g = 19.035
```

```{image} ../fig/coloring_step7.png
:width: 100%
:align: center
```

* The colors become more vivid and varied: the eyes are colored, and bright hair colors appear. The PatchGAN judges each part of the image, so the Generator has to make every part look real, which is probably the reason.
* On the other hand, the colors are not always the same as those of the original images, and some parts have unnatural colors. The hair color cannot be known from a grayscale image, so there are many possible answers.
* The results in this page were obtained with CPU, with one run of each script. The result is different every time.

## Summary
* We made the program in seven steps. The four programs with the training are different in one part each.

| Step | Script | Generator | Discriminator | Generator loss |
|------|--------|-----------|---------------|----------------|
| 4 | `coloring04.py` | Simple encoder-decoder | Fully connected | BCE |
| 5 | `coloring05.py` | Simple encoder-decoder | Fully connected | BCE + L1 |
| 6 | `coloring06.py` | U-Net | Fully connected | BCE + L1 |
| 7 | `coloring07.py` | U-Net | PatchGAN | BCE + L1 |

**Key points:**
- **Image-to-image GAN**: the Generator converts an image to another image, and the Discriminator looks at the pair of the input and the output
- **L1 loss**: makes the output close to the answer; used together with the BCE loss
- **U-Net**: encoder and decoder with skip connections, which keep the details of the input image
- **PatchGAN**: the Discriminator judges each part of the image

### Things to try
* Change `epochs` in `coloring07.py` (e.g. 1, 10, 30) and compare the colorized images.
* Change `lambda_l1` (e.g. 1, 10, 100) and see how the images change.
* Compare the images of steps 5 and 6, and see how the U-Net changes the details of the images.
