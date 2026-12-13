# GAN for MNIST, step 4: step 3 + training (complete program)
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ----- 1. Hyperparameters -----
batch_size = 64      # Number of images in one batch
latent_dim = 64      # Size of the random noise given to the Generator
hidden_dim = 256     # Number of neurons in the hidden layers
image_dim = 28 * 28  # Number of pixels in one image (784)
epochs = 30          # Number of times the whole dataset is used
learning_rate = 2e-4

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

# ----- 5. Loss function and optimizers -----
# Binary Cross Entropy (BCE) loss: how far the output of D is from the label (1: real, 0: fake)
criterion = nn.BCELoss()
optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# The same noise is used before and after the training, to see the change
fixed_noise = torch.randn(16, latent_dim).to(device)
show_images(generator(fixed_noise), "Generated images (before training)")

# ----- 6. Training loop -----
for epoch in range(epochs):
    for real_images, _ in dataloader:
        batch_size_current = real_images.size(0)  # 64 (32 in the last batch)
        real_images = real_images.view(batch_size_current, -1).to(device)
        labels_real = torch.ones(batch_size_current, 1).to(device)   # 1: real
        labels_fake = torch.zeros(batch_size_current, 1).to(device)  # 0: fake

        # --- Step A: train the Discriminator ---
        # Goal: D outputs 1 for the real images and 0 for the fake images
        noise = torch.randn(batch_size_current, latent_dim).to(device)
        fake_images = generator(noise)

        loss_real = criterion(discriminator(real_images), labels_real)
        loss_fake = criterion(discriminator(fake_images.detach()), labels_fake)
        loss_d = loss_real + loss_fake

        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()

        # --- Step B: train the Generator ---
        # Goal: D outputs 1 (real) for the fake images
        noise = torch.randn(batch_size_current, latent_dim).to(device)
        fake_images = generator(noise)

        loss_g = criterion(discriminator(fake_images), labels_real)

        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()

    print(f"Epoch {epoch + 1}/{epochs}: loss_d = {loss_d.item():.3f}, loss_g = {loss_g.item():.3f}")

# ----- 7. Generate images -----
show_images(generator(fixed_noise), "Generated images (after training)")
