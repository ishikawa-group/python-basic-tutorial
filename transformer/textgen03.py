"""Step 3: text generation with a small Transformer (GPT-like model).

Each character looks at the earlier characters with the self-attention,
so the generated text is much better than that of textgen02.py.
Works in Google Colab.
"""

import math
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

class SelfAttention(nn.Module):
    """Multi-head self-attention.

    Each character collects information from the earlier characters.
    The mask prevents looking at the later characters (the answer to predict).
    """

    def __init__(self, embed_dim, num_heads, block_size):
        super().__init__()
        self.num_heads = num_heads
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

        # Lower triangular matrix of 1: position t can look at positions 0, ..., t only.
        # register_buffer: a tensor that is not trained but moves with model.to(device)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape  # batch size, text length, embed_dim
        H = self.num_heads

        # Split into heads: [B, T, C] -> [B, H, T, C/H]
        q = self.query(x).view(B, T, H, C // H).transpose(1, 2)
        k = self.key(x).view(B, T, H, C // H).transpose(1, 2)
        v = self.value(x).view(B, T, H, C // H).transpose(1, 2)

        # Attention weights: how much each position looks at the other positions
        weight = q @ k.transpose(-2, -1) / math.sqrt(C // H)             # [B, H, T, T]
        weight = weight.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # hide the later positions
        weight = torch.softmax(weight, dim=-1)                           # each row sums to 1

        # Weighted sum of the values
        out = weight @ v                                # [B, H, T, C/H]
        out = out.transpose(1, 2).reshape(B, T, C)      # put the heads together: [B, T, C]
        return self.proj(out)


class Block(nn.Module):
    """Transformer block: self-attention + MLP, each with a skip connection."""

    def __init__(self, embed_dim, num_heads, block_size, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention(embed_dim, num_heads, block_size)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))  # collect information from other positions
        x = x + self.dropout(self.mlp(self.norm2(x)))        # process it at each position
        return x


class Transformer(nn.Module):
    """Small GPT-like model: characters -> scores (logits) of the next characters."""

    def __init__(self, vocab_size, block_size, embed_dim=128, num_heads=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)     # what the character is
        self.position_embedding = nn.Embedding(block_size, embed_dim)  # where the character is
        blocks = []
        for _ in range(num_layers):
            blocks.append(Block(embed_dim, num_heads, block_size, dropout))
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx):
        # idx: [B, T] (integers)
        B, T = idx.shape
        position = torch.arange(T, device=idx.device)  # 0, 1, ..., T-1

        x = self.token_embedding(idx) + self.position_embedding(position)  # [B, T, embed_dim]
        x = self.blocks(x)                                                 # [B, T, embed_dim]
        x = self.norm(x)
        return self.head(x)                                                # [B, T, vocab_size]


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
    learning_rate = 1e-3
    embed_dim = 128       # size of the vector expressing each character
    num_heads = 4         # number of heads in the self-attention
    num_layers = 3        # number of Transformer blocks

    # Data: the first 90% for training, the last 10% for test
    text = load_text(data_path)
    tokenizer = Tokenizer(text)
    data = torch.tensor(tokenizer.encode(text))
    n = int(0.9 * len(data))
    train_data, test_data = data[:n], data[n:]

    # Run
    model = Transformer(tokenizer.vocab_size, block_size, embed_dim, num_heads, num_layers).to(device)
    num_params = sum([p.numel() for p in model.parameters()])
    print(f"Number of parameters: {num_params}")
    model = train(model, train_data, test_data, steps, batch_size, block_size, learning_rate)

    print("-" * 50)
    print(generate(model, tokenizer, prompt="\n", length=500, block_size=block_size))
