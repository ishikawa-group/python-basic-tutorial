# Text generation, step 0: skeleton (only the flow of the program, as comments)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, length of the text, ...)
# Use GPU if it is available

# ----- 2. Data -----
# Read the text
# Characters <-> integers (encode, decode)
# The whole text as integers (the first 90%: training data, the last 10%: test data)
# get_batch: random parts of the text (input) and their next characters (target)

# ----- 3. Model -----
# Network: characters (integers) -> scores of the next character

# ----- 4. Generation -----
# generate: make text by predicting the next character again and again

# ----- 5. Training -----
# Loss function and optimizer
# evaluate: average loss for the training data or the test data
# Training loop: one batch -> loss -> update the model
# Text generated after the training
