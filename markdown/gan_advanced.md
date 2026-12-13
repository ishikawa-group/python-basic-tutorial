# GAN advanced topics
* Here some advanced topics about the GAN are explained. Read [the GAN basics page](./gan_basic.md) first.
* As an example, we use the GAN that colorizes grayscale images of anime faces.
* Compared with the GAN in [the GAN basics page](./gan_basic.md), the input and the output are different:
  - The Generator makes a color image **from a grayscale image**, not from random noise. This kind of task is called the *image-to-image* task.
  - The Discriminator looks at **the pair** of a grayscale image and a color image, and judges if the color image is real or made by the Generator.

## Building the program step by step
* As in the GAN basics page, we make the program **little by little**, in seven steps (see [Running the scripts](./pytorch.md#running-the-scripts-of-the-following-pages)).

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

### Preparation
* The images in `gan/data/HFAF-small` are used. This is a subset of the [HFAF dataset](https://github.com/VickkiMars/HFAF-dataset), made with `data/download_hfaf.py` and `data/hfaf_subset.py`.
* The training in steps 4-7 is much faster with GPU. To use GPU in Google Colab, choose the GPU runtime **before** downloading the repository (see [Environment setup](./setup.md)). Changing the runtime later deletes the downloaded files.
* Download the repository as in [the GAN basics page](./gan_basic.md), then execute the scripts in the [gan](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/gan) directory. In Google Colab:
  ```
  %cd /content/python-basic-tutorial/gan
  %run coloring01.py
  ```
* The printed values and images in this page come from one run with CPU. Your values can be a little different.

## Step 1: Dataset
* First, we only prepare the dataset: pairs of a grayscale image (input of the Generator) and a color image (the answer).
* Both are made from the same image file. A color image has 3 channels (red, green, blue), and a grayscale image has 1 channel.
* One `transform` is used for both images. It is the same as in the GAN basics page (the pixel values are converted to [-1, 1]), and `Resize` makes the images 64x64 pixels.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "import os"
:end-before: "class ColoringDataset"
```

* To use our own images, we make a class that inherits `Dataset` of PyTorch. It needs two methods: `__len__` returns the number of data, and `__getitem__` returns the data of the given index.
  - In `__getitem__`, `image.convert("L")` of PIL makes the grayscale image ("L" is the name of the grayscale mode in PIL).

```{literalinclude} ../gan/coloring01.py
:language: python
:pyobject: ColoringDataset
```

### Train-Test Split
* With `random_split` of PyTorch, 80% of the images are used for the training and 20% for the test.
* The colorized images shown after the training are those of the test set: images that the Generator has never seen in the training (see [Avoiding the overfitting](./neural_network.md#avoiding-the-overfitting)).
* `torch.manual_seed(42)` at the top of the script fixes the random numbers. So the split is the same in all the steps (the same test images are shown), and the result is the same when the script is executed again on the same computer.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "dataset = ColoringDataset"
:end-before: "def show_images"
```

### Showing the images
* We also make a function to show the images, which is used in all the steps. Each batch of images is shown in one row.
  - It converts the pixel values from [-1, 1] to [0, 1] (matplotlib needs this range for color images), and shows each image with `plt.subplot` and `plt.imshow`, as in the GAN basics page.
  - `permute` changes the shape from [Channels, Height, Width] to [Height, Width, Channels], which matplotlib needs. `squeeze` removes the channel of the grayscale images ([64, 64, 1] → [64, 64]).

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
* `from torch import nn` is added at the top.
* We start from a very simple Generator with only two layers:
  - **Encoder**: `Conv2d` makes the image smaller (64x64 → 32x32)
  - **Decoder**: `ConvTranspose2d` makes it larger again (32x32 → 64x64)

### Conv2d and ConvTranspose2d
* The convolution is explained in [Neural networks](./neural_network.md). In PyTorch, `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` applies it to images of the shape [Batch, Channels, Height, Width]. `out_channels` is the number of filters, i.e. the number of channels of the output.
* In this page, all the convolutions use `kernel_size=4, stride=2, padding=1`. With this setting, `Conv2d` makes the height and width **half**: (64 - 4 + 2×1) / 2 + 1 = 32 by the formula in Neural networks.
* `nn.ConvTranspose2d` (the *transposed convolution*) does the opposite: with the same setting, it makes the height and width **double**. It has weights like `Conv2d`, so it learns how to make the image larger.
* The following example is the Generator of this step without the activation functions:

```python
import torch
from torch import nn

x = torch.randn(1, 1, 64, 64)  # one grayscale image: [Batch, Channels, Height, Width]

down = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)
h = down(x)
print("after Conv2d:", h.shape)           # torch.Size([1, 32, 32, 32])

up = nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1)
y = up(h)
print("after ConvTranspose2d:", y.shape)  # torch.Size([1, 3, 64, 64])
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
* The following is printed (the values can be a little different on your computer, especially with GPU).

```
Using device: cpu
Shape of the output: torch.Size([16, 1])
Output for the real images (average): 0.516
Output for the fake images (average): 0.510
```

* The Discriminator is **not trained yet**, so the outputs are about 0.5 for both.

## Step 4: Training
* Now we train the two networks. With this step, the program has all the seven parts.
* `from torch.optim import Adam` is added at the top.
* Two hyperparameters for the training are added.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "epochs = 10"
:end-at: "learning_rate = 2e-4"
```

* The loss function and the optimizers are the same as in the GAN basics page: the BCE loss (adversarial loss, see also the example in [PyTorch](./pytorch.md#loss-functions)) and Adam.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 5. Loss functions and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

* The training loop is the same as in the GAN basics page: for each batch, first the Discriminator is trained, then the Generator. Only the inputs are different:
  - The input of the Generator is the grayscale image, not random noise.
  - The Discriminator takes the pair of the grayscale image and the color image.
* `loss_g = loss_gan` looks unnecessary now, but the L1 loss is added in this line in step 5.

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
* The losses are printed after each epoch (the values can be a little different on your computer, especially with GPU).

```
Using device: cpu
Epoch 1/10: loss_d = 0.104, loss_g = 4.186
Epoch 2/10: loss_d = 0.402, loss_g = 2.885
Epoch 3/10: loss_d = 0.239, loss_g = 5.466
Epoch 4/10: loss_d = 0.196, loss_g = 3.372
Epoch 5/10: loss_d = 0.198, loss_g = 4.976
Epoch 6/10: loss_d = 0.095, loss_g = 3.579
Epoch 7/10: loss_d = 0.204, loss_g = 3.943
Epoch 8/10: loss_d = 0.204, loss_g = 5.154
Epoch 9/10: loss_d = 0.463, loss_g = 1.430
Epoch 10/10: loss_d = 0.509, loss_g = 2.606
```

* As in the GAN basics page, the losses do not simply decrease, because the two networks compete. Judge the training by the images.
* After the training, the grayscale inputs (top), colorized images (middle), and original images (bottom) are shown.

```{image} ../fig/coloring_step4.png
:width: 100%
:align: center
```

* The images are colorized, but the colors are wrong: in this run the skin became yellow and the hair orange or dark red, and fine checkered patterns like noise appear.
* With the BCE loss only, the Generator is only told to fool the Discriminator. Nothing tells it to make the colors close to those of the original image.
* Now we have a complete program. In the following steps, we improve it one part at a time.

## Step 5: L1 loss
* In step 4, the Generator was only told to fool the Discriminator. In this step, the **L1 loss** is added to the loss of the Generator, to make the colorized image close to the original image.
* The L1 loss (`nn.L1Loss`) is the average of the absolute differences of the pixel values. The following is the same example as in [PyTorch](./pytorch.md#loss-functions):

```python
import torch
from torch import nn

l1_loss = nn.L1Loss()
fake = torch.tensor([0.5, 0.0, -0.5])  # pixel values of the generated image
real = torch.tensor([0.4, 0.2, -0.5])  # pixel values of the original image
print(l1_loss(fake, real))             # tensor(0.1000) = (0.1 + 0.2 + 0.0) / 3
```

* The two losses of the Generator have different roles:
  - BCE loss only: the images should look real, but the colors can be wrong (step 4).
  - L1 loss only: the colors are close to the answer, but the images tend to be blurry.
  - Both: colors close to the answer, which also look real.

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

* In the training loop, only the training of the Generator is changed: the Generator uses both losses. The Discriminator uses only the BCE loss as before.

```{literalinclude} ../gan/coloring05.py
:language: python
:start-at: "        # --- Train the Generator ---"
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
Epoch 1/10: loss_d = 0.459, loss_g = 18.645
Epoch 2/10: loss_d = 0.134, loss_g = 20.473
Epoch 3/10: loss_d = 0.210, loss_g = 18.030
Epoch 4/10: loss_d = 0.102, loss_g = 17.642
Epoch 5/10: loss_d = 0.092, loss_g = 18.691
Epoch 6/10: loss_d = 0.322, loss_g = 16.325
Epoch 7/10: loss_d = 0.672, loss_g = 13.828
Epoch 8/10: loss_d = 0.127, loss_g = 18.356
Epoch 9/10: loss_d = 0.121, loss_g = 17.265
Epoch 10/10: loss_d = 0.475, loss_g = 15.344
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
* The Generator of step 5 makes the image smaller only once (64x64 → 32x32), so each output pixel is made from a small area of the input.
* The U-Net makes the image smaller three times with the **encoder** (64x64 → 32x32 → 16x16 → 8x8), and larger again with the **decoder**. In the small 8x8 image, each pixel is made from a large area of the input, so the network can know which part of the face it is coloring. The smallest image (`e3`) is called the **bottleneck**.
* But the fine details (edges) are lost in the small image. So the output of each encoder layer is also given to the decoder layer of the same size. These are the **skip connections**. The figure looks like the letter U, so it is called U-Net. The names in the figure are those in the code below ([Channels, Height x Width]).

```
gray [1, 64x64]                                   d1 [3, 64x64] (color)
     │ enc1                                       ▲ dec1
     ▼                                            │
e1 [64, 32x32]  ──────── skip connection ───────▶ d2 [64, 32x32]
     │ enc2                                       ▲ dec2
     ▼                                            │
e2 [128, 16x16] ──────── skip connection ───────▶ d3 [128, 16x16]
     │ enc3                                       ▲ dec3
     ▼                                            │
e3 [256, 8x8] (bottleneck) ───────────────────────┘
```

### Code
* The `3. Generator` part is replaced with the following. A skip connection is made with `torch.cat([..., ...], dim=1)`, which puts two outputs of the same size together along the channels (the same as the grayscale and color images in the Discriminator of step 3).
* `nn.BatchNorm2d` is the batch normalization (see [Neural networks](./neural_network.md)), which makes the training of the deeper network stable.

```{literalinclude} ../gan/coloring06.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- 4. Discriminator -----"
```

* The other parts are the same as step 5. Execute the script. It takes about 7 minutes with CPU.
  ```
  %run coloring06.py
  ```
* The following is printed.

```
Using device: cpu
Epoch 1/10: loss_d = 1.058, loss_g = 13.674
Epoch 2/10: loss_d = 0.686, loss_g = 14.674
Epoch 3/10: loss_d = 0.969, loss_g = 12.157
Epoch 4/10: loss_d = 0.809, loss_g = 11.984
Epoch 5/10: loss_d = 1.099, loss_g = 14.752
Epoch 6/10: loss_d = 1.121, loss_g = 11.941
Epoch 7/10: loss_d = 0.765, loss_g = 12.874
Epoch 8/10: loss_d = 0.532, loss_g = 13.701
Epoch 9/10: loss_d = 0.841, loss_g = 12.171
Epoch 10/10: loss_d = 0.798, loss_g = 10.003
```

```{image} ../fig/coloring_step6.png
:width: 100%
:align: center
```

* The images become sharper, and the colors are different for each image and each part: blond, light brown, and black hair, and the skin with a natural color.
* However, the colors are still plain. For example, the eyes are gray or brown, and the red or purple hair of the original images becomes dark brown. When the answer is not clear from the grayscale image, a "safe" color near the average makes the L1 loss small.

## Step 7: PatchGAN
* In the last step, the Discriminator is replaced with the **PatchGAN**, which is used in pix2pix, a well-known image-to-image GAN.
* The Discriminator of steps 3-6 flattens the whole image and outputs **one value**: is this image real?
* The PatchGAN has only `Conv2d` layers (no flattening), and outputs a **4x4 grid of values**. Each value judges one part (patch) of the image: is this part real?
* So the Generator has to make every part of the image look real.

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

### Code
* The `4. Discriminator` part is replaced with the following. Like the encoder of the U-Net, each `Conv2d` makes the image half the size: 64x64 → 32x32 → 16x16 → 8x8 → 4x4.

```{literalinclude} ../gan/coloring07.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- 5. Loss functions and optimizers -----"
```

* The training loop is not changed. The labels are made with `torch.ones_like(pred_real)` and `torch.zeros_like(pred_fake)`, so they automatically become 4x4 grids of 1s and 0s, the same shape as the output ([16, 1, 4, 4]).
* Execute the script. It takes about 9 minutes with CPU.
  ```
  %run coloring07.py
  ```
* The following is printed.

```
Using device: cpu
Epoch 1/10: loss_d = 1.221, loss_g = 14.103
Epoch 2/10: loss_d = 0.989, loss_g = 14.838
Epoch 3/10: loss_d = 0.733, loss_g = 15.845
Epoch 4/10: loss_d = 0.244, loss_g = 16.806
Epoch 5/10: loss_d = 0.295, loss_g = 17.731
Epoch 6/10: loss_d = 1.127, loss_g = 12.432
Epoch 7/10: loss_d = 0.842, loss_g = 15.948
Epoch 8/10: loss_d = 0.658, loss_g = 15.376
Epoch 9/10: loss_d = 1.535, loss_g = 14.109
Epoch 10/10: loss_d = 1.484, loss_g = 13.537
```

```{image} ../fig/coloring_step7.png
:width: 100%
:align: center
```

* The colors become more vivid and varied: the eyes are colored, and bright hair colors appear. The PatchGAN judges each part of the image, so the Generator has to make every part look real, which is probably the reason.
* On the other hand, the colors are not always the same as those of the original images, and some parts have unnatural colors. The hair color cannot be known from a grayscale image, so there are many possible answers.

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
