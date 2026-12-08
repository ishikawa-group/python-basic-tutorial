"""Step 2: text generation with the simplest model (bigram model).

The model predicts the next character from the current character only.
It does not look at the earlier characters, so the generated text is poor.
Compare the result with the Transformer in textgen03.py.
Works in Google Colab.
"""

import torch
from torch import nn
from torch.optim import Adam

# Device configuration (works in both local and Colab)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Data
# =============================================================================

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
    """Pick up random parts of the text: x is the input, y is the next characters."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


# =============================================================================
# Model
# =============================================================================

class BigramModel(nn.Module):
    """Predict the next character from the current character only.

    The model is just a table of [vocab_size, vocab_size]:
    the row of the current character gives the scores (logits) of the next character.
    """

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        # idx: [B, T] (integers) -> logits: [B, T, vocab_size]
        return self.table(idx)


# =============================================================================
# Training
# =============================================================================

def evaluate(model, data, batch_size, block_size, num_batches=20):
    """Average loss over several random batches."""
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch(data, batch_size, block_size)
            logits = model(x)
            loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))
            total += loss.item()
    return total / num_batches


def train(model, train_data, test_data, steps, batch_size, block_size, learning_rate):
    """Train the model to predict the next character."""
    optimizer = Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_data, batch_size, block_size)

        # logits: [B, T, vocab_size] -> [B*T, vocab_size], y: [B, T] -> [B*T]
        logits = model(x)
        loss = criterion(logits.view(-1, logits.size(-1)), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 500 == 0:
            train_loss = evaluate(model, train_data, batch_size, block_size)
            test_loss = evaluate(model, test_data, batch_size, block_size)
            print(f"Step {step}/{steps}: train loss = {train_loss:.3f}, test loss = {test_loss:.3f}")

    return model


# =============================================================================
# Generation
# =============================================================================

def generate(model, tokenizer, prompt, length, block_size):
    """Generate text by predicting the next character again and again."""
    model.eval()
    idx = torch.tensor([tokenizer.encode(prompt)], device=device)  # [1, T]

    with torch.no_grad():
        for _ in range(length):
            logits = model(idx[:, -block_size:])     # use the last block_size characters
            logits = logits[:, -1, :]                # scores of the next character
            probs = torch.softmax(logits, dim=-1)    # scores -> probabilities
            next_id = torch.multinomial(probs, num_samples=1)  # choose one according to the probabilities
            idx = torch.cat([idx, next_id], dim=1)   # add it to the text

    return tokenizer.decode(idx[0].tolist())


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)
    print(f"Device: {device}")

    data_path = "data/shakespeare.txt"  # path from the "transformer" directory
    steps = 3000
    batch_size = 64
    block_size = 64       # length of the text given to the model
    learning_rate = 1e-2

    # Data: the first 90% for training, the last 10% for test
    text = load_text(data_path)
    tokenizer = Tokenizer(text)
    data = torch.tensor(tokenizer.encode(text))
    n = int(0.9 * len(data))
    train_data, test_data = data[:n], data[n:]

    # Run
    model = BigramModel(tokenizer.vocab_size).to(device)
    model = train(model, train_data, test_data, steps, batch_size, block_size, learning_rate)

    print("-" * 50)
    print(generate(model, tokenizer, prompt="\n", length=300, block_size=block_size))
