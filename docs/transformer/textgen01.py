"""Step 1: prepare the text data (no training).

Run this to understand what a character-level language model learns:
1. load_text() - Read the text file
2. Tokenizer   - Convert characters <-> integers (IDs)
3. get_batch() - Make (input, target) pairs: the target is the next character
"""

import torch


def load_text(path):
    """Read the whole text file as one string."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return text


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


def get_batch(data, batch_size, block_size):
    """Pick up random parts of the text.

    x: block_size characters
    y: the same part shifted by one character (= the next characters)
    """
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x, y


if __name__ == "__main__":
    torch.manual_seed(0)

    # Step 1: load the text
    text = load_text("data/shakespeare.txt")  # path from the "transformer" directory
    print(f"Number of characters: {len(text)}")
    print("First 100 characters:")
    print(text[:100])
    print("-" * 50)

    # Step 2: characters <-> integers
    tokenizer = Tokenizer(text)
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Characters: {tokenizer.chars}")

    ids = tokenizer.encode("Hello")
    print(f"encode('Hello') -> {ids}")
    print(f"decode({ids}) -> {tokenizer.decode(ids)}")
    print("-" * 50)

    # Step 3: make the pairs of input and target
    data = torch.tensor(tokenizer.encode(text))
    x, y = get_batch(data, batch_size=2, block_size=8)
    print(f"x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    for i in range(2):
        print(f"input : {repr(tokenizer.decode(x[i].tolist()))}")
        print(f"target: {repr(tokenizer.decode(y[i].tolist()))}")

    # The model learns to predict the next character at every position
    print("-" * 50)
    for t in range(8):
        context = tokenizer.decode(x[0, :t + 1].tolist())
        target = tokenizer.decode([y[0, t].item()])
        print(f"when the input is {repr(context)}, the next character is {repr(target)}")
