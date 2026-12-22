# GAN advanced topics
* In this page, an advanced topic of the GAN is explained. Read [the GAN basics page](./gan_basic.md) first.
* As an example, we use the GAN that colorizes grayscale images of anime faces.
* Compared with the GAN in [the GAN basics page](./gan_basic.md), the input and the output are different:
  - The Generator makes a color image **from a grayscale image**, not from random noise. This kind of task is called the *image-to-image* task.
  - The Discriminator looks at **the pair** of a grayscale image and a color image, and judges if the color image is real or made by the Generator.
* The main topic is the **U-Net**, the most popular network for image-to-image tasks. We first make the program with a simple Generator, and then replace it with the U-Net to see its effect.

## Building the program step by step
* As in the GAN basics page, we make the program **little by little** (see [Running the scripts](./pytorch.md#running-the-scripts-of-the-following-pages)).
* First, only the flow of the program is written, as comments (`coloring00.py`). This **skeleton** has the same seven parts as in the GAN basics page. Nothing happens when it is executed.

```{literalinclude} ../gan/coloring00.py
:language: python
```

* Then the code is added below the comments of the skeleton, in five steps. The parts that are not written yet stay as comments.

| Step | Script | Parts that are written or changed | What you see |
|------|--------|-----------------------------------|--------------|
| 0 | `coloring00.py` | None (skeleton) | Nothing |
| 1 | `coloring01.py` | 1 and 2 (dataset) | Pairs of grayscale and color images |
| 2 | `coloring02.py` | 3 (Generator, simple) | Images colorized before training |
| 3 | `coloring03.py` | 4 (Discriminator) | Real/fake judgement (before training) |
| 4 | `coloring04.py` | 5, 6, and 7 (training) | Images colorized after the training |
| 5 | `coloring05.py` | 3: replaced with U-Net | Sharper images, different colors for each image |

* In steps 1-3, a part named `Check` at the end of the script shows the result of the step. It is replaced in the next step.
* Only the main parts of the code are shown in this page. See the scripts for the rest (e.g. the `import` lines).

### Preparation
* The images in `gan/data/HFAF-small` are used. This is a subset of the [HFAF dataset](https://github.com/VickkiMars/HFAF-dataset), made with `data/download_hfaf.py` and `data/hfaf_subset.py`.
* The training (steps 4 and 5) is much faster with GPU. In Google Colab, choose the GPU runtime **before** downloading the repository (see [Environment setup](./setup.md)), because changing the runtime later deletes the downloaded files.
* Download the repository as in [the GAN basics page](./gan_basic.md), and execute each script in the [gan](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/gan) directory with `%run`. In Google Colab:
  ```
  %cd /content/python-basic-tutorial/gan
  %run coloring01.py
  ```
* The printed values and images in this page come from one run with CPU. Your values can be a little different.

## Step 1: Dataset
* First, we write the parts `1. Hyperparameters` (`batch_size = 16` and `image_size = 64`) and `2. Dataset` of the skeleton.
* The data are pairs of a grayscale image (input of the Generator, 1 channel) and a color image (the answer, 3 channels). Both are made from the same image file.
* `transform` is the same as in the GAN basics page (the pixel values are converted to [-1, 1]), and `Resize` makes the images 64x64 pixels.
* To use our own images, we make a class that inherits `Dataset` of PyTorch. It needs two methods: `__len__` returns the number of data, and `__getitem__` returns the data of the given index.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "# ----- 2. Dataset -----"
:end-before: "dataset = ColoringDataset"
```

* With `random_split`, 80% of the images are used for the training and 20% for the test. The colorized images shown in this page are those of the test set: images that the Generator has never seen in the training (see [Avoiding the overfitting](./neural_network_cnn.md#avoiding-the-overfitting)).
* `torch.manual_seed(42)` at the top of the script fixes the random numbers, so the same test images are shown in all the steps.

```{literalinclude} ../gan/coloring01.py
:language: python
:start-at: "dataset = ColoringDataset"
:end-before: "# show_images:"
```

* The script also has the function `show_images`, which shows each batch of images in one row with matplotlib.
* The `Check` part prints the number of images and the shapes of one batch, and shows the images. Execute `coloring01.py` (`cuda` is printed instead of `cpu` when GPU is used):

```
Using device: cpu
Number of images: 5085 (training), 1271 (test)
Shape of the grayscale images: torch.Size([16, 1, 64, 64])
Shape of the color images: torch.Size([16, 3, 64, 64])
Range of the pixel values: -1.0 to 1.0
```

* One batch has 16 images. The shape is [Batch, Channels, Height, Width].

## Step 2: Generator
* Next, we write the part `3. Generator`, which makes a color image (3 channels) from a grayscale image (1 channel).
* In the GAN basics page, the images were treated as 784 numbers in a row. Here we use the **convolution**, which is suitable for images (see [Convolutional neural networks](./neural_network_cnn.md)).
  - `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` applies the convolution to images of the shape [Batch, Channels, Height, Width]. `out_channels` is the number of filters, i.e. the number of channels of the output.
  - In this page, all the convolutions use `kernel_size=4, stride=2, padding=1`. With this setting, `Conv2d` makes the height and width **half**: (64 - 4 + 2×1) / 2 + 1 = 32.
  - `nn.ConvTranspose2d` (the *transposed convolution*) does the opposite: with the same setting, it makes the height and width **double**. It also has weights, so it learns how to make the image larger.
* We start from a very simple Generator with only two layers: the **encoder** (`Conv2d`) makes the image smaller, and the **decoder** (`ConvTranspose2d`) makes it larger again.

```{literalinclude} ../gan/coloring02.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- 4. Discriminator -----"
```

* The `Check` part gives the grayscale images of the test set to the Generator. Execute `coloring02.py`:

```
Using device: cpu
Shape of the input (grayscale): torch.Size([16, 1, 64, 64])
Shape of the output (colorized): torch.Size([16, 3, 64, 64])
```

* The images of 1 channel are converted to the images of 3 channels of the same size. The Generator is **not trained yet**, so the images that are shown have meaningless colors.

## Step 3: Discriminator
* Then we write the part `4. Discriminator`.
* It takes **two images**: the grayscale image and the color image. They are put together with `torch.cat` to make an image of 4 channels (1 + 3).
  - By looking at both, the Discriminator can judge if the colors are suitable *for that grayscale image*. This is called the *conditional GAN*.
* The rest is the same as the Discriminator in the GAN basics page: the image is flattened to numbers in a row (`nn.Flatten`), and passed to the fully connected layers.

```{literalinclude} ../gan/coloring03.py
:language: python
:start-at: "# ----- 4. Discriminator -----"
:end-before: "# ----- 5. Loss functions and optimizers -----"
```

* The `Check` part gives the pairs with the real color images, and the pairs with the images made by the Generator. Execute `coloring03.py`:

```
Using device: cpu
Shape of the output: torch.Size([16, 1])
Output for the real images (average): 0.516
Output for the fake images (average): 0.510
```

* The Discriminator is **not trained yet**, so the outputs are about 0.5 for both.

## Step 4: Training
* Now we train the two networks: we write the remaining parts 5, 6, and 7, and the `Check` part is removed. With this step, all the seven parts are written.
* Three hyperparameters are added.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "epochs = 10"
:end-at: "lambda_l1 = 100"
```

* The loss of the Generator is the sum of two losses:
  - **BCE loss** (adversarial loss), as in the GAN basics page: the colorized image should look real to the Discriminator.
  - **L1 loss** (`nn.L1Loss`): the average of the absolute differences of the pixel values between the colorized image and the original image (see the example in [PyTorch](./pytorch.md#loss-functions)). It makes the colors close to the answer.
* With the BCE loss only, nothing tells the Generator to make the colors close to the answer: in our run, the skin became yellow and the hair orange. With the L1 loss only, the images tend to be blurry. So both are used.
* The L1 loss is much smaller than the BCE loss, so it is multiplied by `lambda_l1`.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 5. Loss functions and optimizers -----"
:end-before: "# ----- 6. Training loop -----"
```

* The training loop is the same as in the GAN basics page: for each batch, first the Discriminator is trained, then the Generator. The differences are:
  - The input of the Generator is the grayscale image, not random noise.
  - The Discriminator takes the pair of the grayscale image and the color image.
  - The L1 loss is added to the loss of the Generator. The Discriminator uses only the BCE loss.
* After the training (part 7), the grayscale images of the test set are colorized. `generator.eval()` switches the Generator to the evaluation mode (see [PyTorch](./pytorch.md)). It matters in step 5, where the Generator has the batch normalization.

```{literalinclude} ../gan/coloring04.py
:language: python
:start-at: "# ----- 6. Training loop -----"
```

* Execute `coloring04.py`. It takes about 3 minutes with CPU. The losses are printed after each epoch.

```
Using device: cpu
Epoch 1/10: loss_d = 0.459, loss_g = 18.645
Epoch 2/10: loss_d = 0.134, loss_g = 20.473
...
Epoch 10/10: loss_d = 0.475, loss_g = 15.344
```

* As in the GAN basics page, the losses do not simply decrease, because the two networks compete. Judge the training by the images. (`loss_g` is large because it includes the L1 loss multiplied by 100.)
* After the training, the grayscale inputs (top), colorized images (middle), and original images (bottom) are shown.

```{image} ../fig/coloring_step4.png
:width: 100%
:align: center
```

* The images are colorized with natural colors of skin and hair.
* However, all the images have similar brownish colors, and the images are a little rough. The Generator has only two layers and each output pixel is made from a small area of the input, so it cannot know which part of the face it is coloring.

## Step 5: U-Net
* In this step, the Generator is replaced with the **U-Net**. It is used not only in GANs but also in many other tasks that make an image from an image.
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

* The `3. Generator` part is replaced with the following. A skip connection is made with `torch.cat([..., ...], dim=1)`, which puts two outputs of the same size together along the channels (the same as the grayscale and color images in the Discriminator).
* `nn.BatchNorm2d` is the batch normalization (see [Batch Normalization](./neural_network_cnn.md#batch-normalization)), which makes the training of the deeper network stable.

```{literalinclude} ../gan/coloring05.py
:language: python
:start-at: "# ----- 3. Generator -----"
:end-before: "# ----- 4. Discriminator -----"
```

* The other parts are the same as step 4. Execute `coloring05.py`. It takes about 7 minutes with CPU.

```{image} ../fig/coloring_step5.png
:width: 100%
:align: center
```

* The images become sharper, and the colors are different for each image and each part: blond, light brown, and black hair, and the skin with a natural color.
* However, the colors are still plain. For example, the eyes are gray or brown, and the red or purple hair of the original images becomes dark brown. When the answer is not clear from the grayscale image, a "safe" color near the average makes the L1 loss small.
* **Extension: PatchGAN.** The Discriminator can also be improved. The *PatchGAN*, used in pix2pix (a well-known image-to-image GAN), has only `Conv2d` layers and outputs a 4x4 grid of values instead of one value. Each value judges one part (patch) of the image, so the Generator has to make every part look real.
  - `coloring_patchgan.py` in the same directory is `coloring05.py` with this Discriminator (about 9 minutes with CPU). In our run, the colors became more vivid (e.g. the eyes were colored), but some parts had unnatural colors.
    ```
    %run coloring_patchgan.py
    ```

## Summary
* We made the program in five steps. Steps 4 and 5 are different only in the Generator, so the difference of the images shows the effect of the U-Net.

**Key points:**
- **Image-to-image GAN**: the Generator converts an image to another image, and the Discriminator looks at the pair of the input and the output
- **L1 loss**: makes the output close to the answer; used together with the BCE loss
- **U-Net**: encoder and decoder with skip connections, which keep the details of the input image

### Things to try
* Change `epochs` in `coloring05.py` (e.g. 1, 10, 30) and compare the colorized images.
* Change `lambda_l1` (e.g. 0, 10, 100) and see how the images change. With 0, only the BCE loss is used.
* Execute `coloring_patchgan.py`, and compare the images with those of step 5.
