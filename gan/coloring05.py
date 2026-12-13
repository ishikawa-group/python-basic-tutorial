# GAN for colorization, step 5: L1 loss is added to the loss of the Generator
import os
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.utils import make_grid

# ----- 1. Hyperparameters -----
batch_size = 16      # Number of images in one batch
image_size = 64      # The images are resized to image_size x image_size pixels
epochs = 10          # Number of times the whole training set is used
learning_rate = 2e-4
lambda_l1 = 100      # Weight of the L1 loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Dataset -----
# Color image: 3 channels (RGB), pixel values in [-1, 1]
color_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])
# Grayscale image: 1 channel, pixel values in [-1, 1]
gray_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class ColoringDataset(Dataset):
    """Pairs of (grayscale image, color image) made from the images in a directory."""

    def __init__(self, root):
        self.paths = []
        for name in sorted(os.listdir(root)):
            if name.endswith(".jpg"):
                self.paths.append(os.path.join(root, name))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        return gray_transform(image), color_transform(image)


dataset = ColoringDataset("data/HFAF-small")  # path from the "gan" directory

# 80% of the images are used for the training, and 20% for the test.
# The seed is fixed, so that the split is the same every time.
# (torch.Generator makes random numbers. It is not the Generator of GAN.)
test_size = int(0.2 * len(dataset))
train_size = len(dataset) - test_size
train_dataset, test_dataset = random_split(
    dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42)
)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# The first batch of the test set is used to show the results
test_gray, test_real = next(iter(test_loader))
test_gray, test_real = test_gray.to(device), test_real.to(device)


def show_images(image_rows, title):
    """Show the first 8 images of each batch in image_rows (one batch in one row)."""
    rows = []
    for images in image_rows:
        images = images[:8].detach().cpu() * 0.5 + 0.5  # [-1, 1] -> [0, 1]
        if images.size(1) == 1:
            images = images.repeat(1, 3, 1, 1)          # grayscale -> 3 channels
        rows.append(images)
    grid = make_grid(torch.cat(rows), nrow=8, padding=2)
    plt.figure(figsize=(12, 1.6 * len(rows)))
    plt.imshow(grid.permute(1, 2, 0).clamp(0, 1))
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# ----- 3. Generator -----
class Generator(nn.Module):
    """Grayscale image (1 channel) -> color image (3 channels). Simple encoder-decoder."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # Encoder: 64x64 -> 32x32
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            # Decoder: 32x32 -> 64x64
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # Pixel values in [-1, 1]
        )

    def forward(self, gray):
        return self.model(gray)


generator = Generator().to(device)

# ----- 4. Discriminator -----
class Discriminator(nn.Module):
    """Pair of (grayscale image, color image) -> probability that the color image is real."""

    def __init__(self):
        super().__init__()
        input_dim = (1 + 3) * image_size * image_size  # grayscale (1 channel) + color (3 channels)
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),  # Probability in [0, 1]
        )

    def forward(self, gray, color):
        x = torch.cat([gray, color], dim=1)  # [B, 4, 64, 64]
        return self.model(x)                 # [B, 1]


discriminator = Discriminator().to(device)

# ----- 5. Loss functions and optimizers -----
# Binary Cross Entropy (BCE) loss: how far the output of D is from the label (1: real, 0: fake)
bce_loss = nn.BCELoss()
# L1 loss: average difference between the pixels of two images
l1_loss = nn.L1Loss()
optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# ----- 6. Training loop -----
for epoch in range(epochs):
    for gray, real in train_loader:
        gray = gray.to(device)
        real = real.to(device)
        fake = generator(gray)

        # --- Step A: train the Discriminator ---
        pred_real = discriminator(gray, real)
        pred_fake = discriminator(gray, fake.detach())
        loss_real = bce_loss(pred_real, torch.ones_like(pred_real))   # real -> 1
        loss_fake = bce_loss(pred_fake, torch.zeros_like(pred_fake))  # fake -> 0
        loss_d = (loss_real + loss_fake) / 2

        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()

        # --- Step B: train the Generator ---
        pred_fake = discriminator(gray, fake)
        loss_gan = bce_loss(pred_fake, torch.ones_like(pred_fake))    # want D to say "real"
        loss_l1 = l1_loss(fake, real)                                 # want the image close to the original
        loss_g = loss_gan + lambda_l1 * loss_l1

        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()

    print(f"Epoch {epoch + 1}/{epochs}: loss_d = {loss_d.item():.3f}, loss_g = {loss_g.item():.3f}")

# ----- 7. Colorize the test images -----
generator.eval()
with torch.no_grad():
    fake = generator(test_gray)

show_images([test_gray, fake, test_real],
            "Top: grayscale input  |  Middle: colorized  |  Bottom: original")
