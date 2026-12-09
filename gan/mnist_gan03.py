# GAN for MNIST, step 3: step 2 + Discriminator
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


# ----- 4. Discriminator -----
class Discriminator(nn.Module):
    """Image (image_dim) -> probability that the image is real (1 value)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Probability in [0, 1]
        )

    def forward(self, x):
        return self.model(x)


discriminator = Discriminator().to(device)

# ----- Check: give real and fake images to the Discriminator -----
# Real images: [64, 1, 28, 28] -> [64, 784]
real_images, _ = next(iter(dataloader))
real_images = real_images.view(-1, image_dim).to(device)

# Fake images made by the Generator
noise = torch.randn(batch_size, latent_dim).to(device)
fake_images = generator(noise)

d_output_real = discriminator(real_images)
d_output_fake = discriminator(fake_images)
print("Shape of the output:", d_output_real.shape)
print(f"Output for the real images (average): {d_output_real.mean().item():.3f}")
print(f"Output for the fake images (average): {d_output_fake.mean().item():.3f}")
