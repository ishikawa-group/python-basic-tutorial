# GAN for colorization, step 0: skeleton (only the flow of the program, as comments)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, size of the images, ...)
# Use GPU if it is available

# ----- 2. Dataset -----
# Transform: resize the image, and convert the pixel values to [-1, 1]
# ColoringDataset: pairs of (grayscale image, color image) from the image files
# 80% of the images are used for the training, and 20% for the test
# The first batch of the test set is used to show the results
# show_images: a function to show the images, one batch in one row

# ----- 3. Generator -----
# Network: grayscale image -> color image

# ----- 4. Discriminator -----
# Network: grayscale image + color image -> probability that the color image is real

# ----- 5. Loss functions and optimizers -----
# BCE loss: how far the output of D is from the label (1: real, 0: fake)
# L1 loss: average difference between the pixels of two images
# Optimizers: one for each network

# ----- 6. Training loop -----
# Repeat for each batch of the pairs (grayscale image, real color image):
#   1. colorize the grayscale images with the Generator (fake color images)
#   2. train the Discriminator (real -> 1, fake -> 0)
#   3. train the Generator (to make the Discriminator say "real" to the fake images,
#      and to make the fake images close to the real images)

# ----- 7. Colorize the test images -----
# Colorize the test images with the trained Generator, and show them
