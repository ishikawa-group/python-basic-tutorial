# Text generation, step 1: data (text -> integers -> batches)
import torch

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
batch_size = 64        # Number of texts in one batch
block_size = 64        # Length of each text (number of characters)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Data -----
# Short stories for small children, from TinyStories (about 1.1 million characters)
with open("data/stories.txt", "r", encoding="utf-8") as f:  # path from the "transformer" directory
    text = f.read()


class Tokenizer:
    """Convert a string to a list of integers (encode), and back (decode)."""

    def __init__(self, text):
        self.chars = sorted(set(text))    # all the characters used in the text
        self.vocab_size = len(self.chars)
        self.char_to_id = {}
        for i, c in enumerate(self.chars):
            self.char_to_id[c] = i

    def encode(self, string):
        return [self.char_to_id[c] for c in string]

    def decode(self, ids):
        return "".join([self.chars[i] for i in ids])


tokenizer = Tokenizer(text)
vocab_size = tokenizer.vocab_size  # Number of kinds of the characters

# The whole text as integers: the first 90% is for the training, the last 10% is for the test
data = torch.tensor(tokenizer.encode(text))
n = int(0.9 * len(data))
train_data, test_data = data[:n], data[n:]


def get_batch(data):
    """Pick up random parts of the text.

    x: block_size characters
    y: the same part shifted by one character (= the next characters)
    """
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


# ----- Check: look at the data -----
print(f"Number of characters: {len(text)}")
print("First 100 characters:")
print(text[:100])
print("-" * 50)

# Characters <-> integers
print(f"Number of kinds of the characters (vocab_size): {vocab_size}")
print(f"Characters: {tokenizer.chars}")
ids = tokenizer.encode("Hello")
print(f"encode('Hello') -> {ids}")
print(f"decode({ids}) -> {tokenizer.decode(ids)}")
print("-" * 50)

# One batch: pairs of the input and the target
x, y = get_batch(train_data)
print(f"Shape of x: {x.shape}, shape of y: {y.shape}")
print(f"x[0] (first 8): {x[0, :8].tolist()} = {repr(tokenizer.decode(x[0, :8].tolist()))}")
print(f"y[0] (first 8): {y[0, :8].tolist()} = {repr(tokenizer.decode(y[0, :8].tolist()))}")

# The model learns to predict the next character at every position
for t in range(8):
    context = tokenizer.decode(x[0, :t + 1].tolist())
    target = tokenizer.decode([y[0, t].item()])
    print(f"when the input is {repr(context)}, the next character is {repr(target)}")
