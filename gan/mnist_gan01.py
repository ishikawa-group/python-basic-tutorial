# GAN for MNIST, step 1: load the dataset and show some images
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, size of the noise, ...)
batch_size = 64      # Number of images in one batch

# ----- 2. Dataset -----
# Load the MNIST dataset: 60,000 images of handwritten digits
# Pixel values are converted from [0, 1] to [-1, 1], which makes the training of GAN stable.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


# show_images: a function to show the first 16 images
def show_images(images, title):
    """Show the first 16 images."""
    images = images.detach().cpu().view(-1, 28, 28)
    plt.figure(figsize=(5, 5))
    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(images[i], cmap="gray", vmin=-1, vmax=1)
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# ----- 3. Generator -----
# Network: random noise -> image

# ----- 4. Discriminator -----
# Network: image -> probability that the image is real

# ----- 5. Loss function and optimizers -----
# BCE loss: how far the output of D is from the label (1: real, 0: fake)
# Optimizers: one for each network
# The same noise is used before and after the training, to see the change

# ----- 6. Training loop -----
# Repeat for each batch of the real images:
#   1. make fake images with the Generator
#   2. train the Discriminator (real -> 1, fake -> 0)
#   3. train the Generator (to make the Discriminator say "real" to the fake images)

# ----- 7. Generate images -----
# Show the images generated from the same noise, after the training

# ----- Check: show the real images -----
# Take one batch. The labels (which digit it is) are not used in GAN.
real_images, _ = next(iter(train_loader))
print("Shape of one batch:", real_images.shape)
print("Range of the pixel values:", real_images.min().item(), "to", real_images.max().item())
show_images(real_images, "Real images")
