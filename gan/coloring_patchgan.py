# GAN for colorization, extension: the Discriminator of step 5 is replaced with PatchGAN
import os
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms

torch.manual_seed(42)  # the same random numbers every time

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, size of the images, ...)
batch_size = 16      # Number of images in one batch
image_size = 64      # The images are resized to image_size x image_size pixels
epochs = 10          # Number of times the whole training set is used
learning_rate = 2e-4
lambda_l1 = 100      # Weight of the L1 loss

# Use GPU if it is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Dataset -----
# Transform: resize the image, and convert the pixel values to [-1, 1]
# (the same range as in the GAN basics page)
transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


# ColoringDataset: pairs of (grayscale image, color image) from the image files
class ColoringDataset(Dataset):
    """Pairs of (grayscale image, color image) made from the image files."""

    def __init__(self, root):
        self.paths = []
        for name in sorted(os.listdir(root)):
            if name.endswith(".jpg"):
                self.paths.append(os.path.join(root, name))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        image = Image.open(self.paths[idx]).convert("RGB")
        gray = transform(image.convert("L"))  # grayscale image: 1 channel ("L")
        color = transform(image)              # color image: 3 channels (RGB)
        return gray, color


dataset = ColoringDataset("data/HFAF-small")  # path from the "gan" directory

# 80% of the images are used for the training, and 20% for the test
train_dataset, test_dataset = random_split(dataset, [0.8, 0.2])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# The first batch of the test set is used to show the results
test_gray, test_real = next(iter(test_loader))
test_gray, test_real = test_gray.to(device), test_real.to(device)


# show_images: a function to show the images, one batch in one row
def show_images(image_rows, title):
    """Show the first 8 images of each batch in image_rows (one batch in one row)."""
    n_rows = len(image_rows)
    plt.figure(figsize=(12, 1.6 * n_rows))
    for row in range(n_rows):
        for i in range(8):
            image = image_rows[row][i].detach().cpu() * 0.5 + 0.5  # [-1, 1] -> [0, 1]
            image = image.permute(1, 2, 0).squeeze()  # [C, H, W] -> [H, W, C] for matplotlib
            plt.subplot(n_rows, 8, row * 8 + i + 1)
            plt.imshow(image, cmap="gray", vmin=0, vmax=1)  # cmap is used only for grayscale
            plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


# ----- 3. Generator -----
# Network: grayscale image -> color image
class Generator(nn.Module):
    """Grayscale image (1 channel) -> color image (3 channels). U-Net.

    - Encoder: makes the image smaller step by step
    - Decoder: makes it larger again
    - Skip connections: the outputs of the encoder are also given to the decoder
    """

    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = nn.Sequential(  # 64x64 -> 32x32
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
        )
        self.enc2 = nn.Sequential(  # 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.enc3 = nn.Sequential(  # 16x16 -> 8x8 (bottleneck)
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        # Decoder
        self.dec3 = nn.Sequential(  # 8x8 -> 16x16
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        # Input: 128 (from dec3) + 128 (skip connection from enc2) = 256 channels
        self.dec2 = nn.Sequential(  # 16x16 -> 32x32
            nn.ConvTranspose2d(256, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # Input: 64 (from dec2) + 64 (skip connection from enc1) = 128 channels
        self.dec1 = nn.Sequential(  # 32x32 -> 64x64
            nn.ConvTranspose2d(128, 3, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # Pixel values in [-1, 1]
        )

    def forward(self, gray):
        # Encoder
        e1 = self.enc1(gray)  # [B, 64, 32, 32]
        e2 = self.enc2(e1)    # [B, 128, 16, 16]
        e3 = self.enc3(e2)    # [B, 256, 8, 8]

        # Decoder with skip connections
        d3 = self.dec3(e3)                          # [B, 128, 16, 16]
        d2 = self.dec2(torch.cat([d3, e2], dim=1))  # [B, 64, 32, 32]
        d1 = self.dec1(torch.cat([d2, e1], dim=1))  # [B, 3, 64, 64]
        return d1


generator = Generator().to(device)

# ----- 4. Discriminator -----
# Network: grayscale image + color image -> probability that the color image is real
class Discriminator(nn.Module):
    """Pair of (grayscale image, color image) -> grid of probabilities (PatchGAN).

    Each value of the 4x4 grid is the probability that a part (patch) of the image is real.
    """

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            # Input: 4 channels (grayscale 1 + color 3), 64x64 -> 32x32
            nn.Conv2d(4, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            # 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            # 16x16 -> 8x8
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            # 8x8 -> 4x4 (grid of patches)
            nn.Conv2d(256, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # Probability in [0, 1]
        )

    def forward(self, gray, color):
        x = torch.cat([gray, color], dim=1)  # [B, 4, 64, 64]
        return self.model(x)                 # [B, 1, 4, 4]


discriminator = Discriminator().to(device)

# ----- 5. Loss functions and optimizers -----
# BCE loss: how far the output of D is from the label (1: real, 0: fake)
bce_loss = nn.BCELoss()
# L1 loss: average difference between the pixels of two images
l1_loss = nn.L1Loss()
# Optimizers: one for each network
optimizer_g = Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_d = Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# ----- 6. Training loop -----
# Repeat for each batch of the pairs (grayscale image, real color image):
#   1. colorize the grayscale images with the Generator (fake color images)
#   2. train the Discriminator (real -> 1, fake -> 0)
#   3. train the Generator (to make the Discriminator say "real" to the fake images,
#      and to make the fake images close to the real images)
for epoch in range(epochs):
    for gray, real in train_loader:
        gray = gray.to(device)
        real = real.to(device)
        fake = generator(gray)

        # --- Train the Discriminator ---
        pred_real = discriminator(gray, real)
        pred_fake = discriminator(gray, fake.detach())
        loss_real = bce_loss(pred_real, torch.ones_like(pred_real))   # real -> 1
        loss_fake = bce_loss(pred_fake, torch.zeros_like(pred_fake))  # fake -> 0
        loss_d = loss_real + loss_fake

        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()

        # --- Train the Generator ---
        pred_fake = discriminator(gray, fake)
        # BCE loss: want D to say "real"
        loss_gan = bce_loss(pred_fake, torch.ones_like(pred_fake))
        # L1 loss: want the image close to the original
        loss_l1 = l1_loss(fake, real)
        loss_g = loss_gan + lambda_l1 * loss_l1

        optimizer_g.zero_grad()
        loss_g.backward()
        optimizer_g.step()

    print(f"Epoch {epoch + 1}/{epochs}: "
          f"loss_d = {loss_d.item():.3f}, loss_g = {loss_g.item():.3f}")

# ----- 7. Colorize the test images -----
# Colorize the test images with the trained Generator, and show them
generator.eval()
with torch.no_grad():
    fake = generator(test_gray)

show_images([test_gray, fake, test_real],
            "Top: grayscale input  |  Middle: colorized  |  Bottom: original")
