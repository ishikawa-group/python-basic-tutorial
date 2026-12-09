# GAN for MNIST, step 2: step 1 + Generator
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ----- 1. Hyperparameters -----
batch_size = 64      # Number of images in one batch
latent_dim = 64      # Size of the random noise given to the Generator
hidden_dim = 256     # Number of neurons in the hidden layers
image_dim = 28 * 28  # Number of pixels in one image (784)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Dataset -----
# 60,000 images of handwritten digits.
# Pixel values are converted from [0, 1] to [-1, 1], which makes the training of GAN stable.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])
train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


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
class Generator(nn.Module):
    """Random noise (latent_dim) -> image (image_dim)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, image_dim),
            nn.Tanh(),  # Pixel values in [-1, 1]
        )

    def forward(self, z):
        return self.model(z)


generator = Generator().to(device)

# ----- Check: generate images from random noise -----
noise = torch.randn(16, latent_dim).to(device)
fake_images = generator(noise)
print("Shape of the noise:", noise.shape)
print("Shape of the generated images:", fake_images.shape)

real_images, _ = next(iter(dataloader))
show_images(real_images, "Real images")
show_images(fake_images, "Generated images (before training)")
