# Text generation, step 1: data (text -> integers -> batches)
import torch

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, length of the text, ...)
batch_size = 64        # Number of texts in one batch
block_size = 64        # Length of each text (number of characters)

# Use GPU if it is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Data -----
# Read the text
# (short stories for small children, from TinyStories: about 1.1 million characters)
with open("data/stories.txt", "r", encoding="utf-8") as f:  # path from the "transformer" directory
    text = f.read()

# Characters <-> integers (encode, decode)
chars = sorted(set(text))   # all the characters used in the text
vocab_size = len(chars)     # Number of kinds of the characters


def encode(string):
    """String -> list of integers (the position of each character in chars)."""
    return [chars.index(c) for c in string]


def decode(ids):
    """List of integers -> string."""
    return "".join([chars[i] for i in ids])


# The whole text as integers (the first 90%: training data, the last 10%: test data)
data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train_data, test_data = data[:n], data[n:]


# get_batch: random parts of the text (input) and their next characters (target)
def get_batch(data):
    """Pick up random parts of the text.

    x: block_size characters
    y: the same part shifted by one character (= the next characters)
    """
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


# ----- 3. Model -----
# Network: characters (integers) -> scores of the next character

# ----- 4. Generation -----
# generate: make text by predicting the next character again and again

# ----- 5. Training -----
# Loss function and optimizer
# evaluate: average loss for the training data or the test data
# Training loop: one batch -> loss -> update the model
# Text generated after the training

# ----- Check: look at the data -----
print(f"Number of characters: {len(text)}")
print("First 100 characters:")
print(text[:100])
print("-" * 50)

# Characters <-> integers
print(f"Number of kinds of the characters (vocab_size): {vocab_size}")
print("Characters:", repr("".join(chars)))
ids = encode("Hello")
print(f"encode('Hello') -> {ids}")
print(f"decode({ids}) -> {decode(ids)}")
print("-" * 50)

# One batch: pairs of the input and the target
x, y = get_batch(train_data)
print(f"Shape of x: {x.shape}, shape of y: {y.shape}")
print(f"x[0] (first 8): {x[0, :8].tolist()} = {repr(decode(x[0, :8].tolist()))}")
print(f"y[0] (first 8): {y[0, :8].tolist()} = {repr(decode(y[0, :8].tolist()))}")

# The model learns to predict the next character at every position
for t in range(4):
    context = decode(x[0, :t + 1].tolist())
    target = decode([y[0, t].item()])
    print(f"when the input is {repr(context)}, the next character is {repr(target)}")
