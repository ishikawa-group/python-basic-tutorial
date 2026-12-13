# GAN for colorization, step 1: dataset
import os
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.utils import make_grid

# ----- 1. Hyperparameters -----
batch_size = 16      # Number of images in one batch
image_size = 64      # The images are resized to image_size x image_size pixels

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


# ----- Check: look at the dataset -----
print(f"Number of images: {len(train_dataset)} (training), {len(test_dataset)} (test)")
print("Shape of the grayscale images:", test_gray.shape)
print("Shape of the color images:", test_real.shape)
print(f"Range of the pixel values: {test_real.min().item():.1f} to {test_real.max().item():.1f}")

show_images([test_gray, test_real], "Top: grayscale  |  Bottom: color (original)")
