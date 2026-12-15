# GAN for MNIST, step 0: skeleton (only the flow of the program, as comments)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, size of the noise, ...)

# ----- 2. Dataset -----
# Load the MNIST dataset: 60,000 images of handwritten digits
# show_images: a function to show the first 16 images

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
