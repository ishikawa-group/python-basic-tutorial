# Chatbot: the Transformer of textgen04.py is trained with conversations, and used as a chatbot
import math
import torch
from torch import nn
from torch.optim import Adam

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, length of the text, ...)
batch_size = 64        # Number of texts in one batch
block_size = 128       # Length of each text (number of characters): longer, to remember the conversation
steps = 3000           # Number of training steps (one batch is used in one step)
learning_rate = 2e-3   # larger than textgen04.py, so that the bot learns to copy the names faster
embed_dim = 128        # Size of the vector expressing each character
num_heads = 4          # Number of heads in the self-attention
num_layers = 3         # Number of Transformer blocks
dropout = 0.1          # Ratio of the values set to zero randomly during the training

# Use GPU if it is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Data -----
# Read the text
# (simple conversations made by data/make_chat.py: about 1 million characters)
with open("data/chat.txt", "r", encoding="utf-8") as f:  # path from the "transformer" directory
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
class SelfAttention(nn.Module):
    """Self-attention.

    Each character collects information from the earlier characters.
    The mask prevents looking at the later characters (the answer to predict).
    """

    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size  # size of the query, key, and value vectors
        self.query = nn.Linear(embed_dim, head_size)
        self.key = nn.Linear(embed_dim, head_size)
        self.value = nn.Linear(embed_dim, head_size)

    def forward(self, x):
        T = x.shape[1]  # text length
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Attention weights: how much each position looks at the other positions
        weight = q @ k.transpose(-2, -1) / math.sqrt(self.head_size)  # [B, T, T]

        # Mask: position t can look at positions 0, ..., t only
        mask = torch.tril(torch.ones(T, T, device=device))
        weight = weight.masked_fill(mask == 0, float("-inf"))         # hide the later positions
        weight = torch.softmax(weight, dim=-1)                        # each row sums to 1

        # Weighted sum of the values
        return weight @ v                                             # [B, T, head_size]


class MultiHeadAttention(nn.Module):
    """Several self-attentions (heads) in parallel; their outputs are put together."""

    def __init__(self):
        super().__init__()
        head_size = embed_dim // num_heads  # 128 // 4 = 32
        self.heads = nn.ModuleList([SelfAttention(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # [B, T, embed_dim]
        return self.proj(out)


class Block(nn.Module):
    """Transformer block: self-attention + MLP, each with a skip connection."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention()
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

    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)     # what the character is
        self.position_embedding = nn.Embedding(block_size, embed_dim)  # where the character is
        self.blocks = nn.ModuleList([Block() for _ in range(num_layers)])
        self.norm = nn.LayerNorm(embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size)  # vector -> scores of the next character

    def forward(self, ids):
        # ids: [B, T] (IDs of the characters)
        B, T = ids.shape
        position = torch.arange(T, device=device)  # 0, 1, ..., T-1

        x = self.token_embedding(ids) + self.position_embedding(position)  # [B, T, embed_dim]
        for block in self.blocks:
            x = block(x)                                                   # [B, T, embed_dim]
        x = self.norm(x)
        return self.output(x)                                              # [B, T, vocab_size]


model = Transformer().to(device)
print(f"Number of parameters: {sum([p.numel() for p in model.parameters()])}")

# ----- 4. Generation -----
# reply: make the answer of the bot by predicting the next character until the end of the line
def reply(history):
    """Generate the answer of the bot: the next characters until the end of the line."""
    model.eval()
    ids = torch.tensor([encode(history)], device=device)  # [1, T]

    with torch.no_grad():
        for _ in range(100):                         # 100 characters at most
            logits = model(ids[:, -block_size:])     # use the last block_size characters
            logits = logits[:, -1, :]                # scores of the next character
            next_id = torch.argmax(logits, dim=-1, keepdim=True)  # choose the character with the highest score
            if decode([next_id.item()]) == "\n":
                break                                # the answer ends at the end of the line
            ids = torch.cat([ids, next_id], dim=1)   # add it to the text

    return decode(ids[0].tolist())[len(history):]   # only the new part (the answer)


# ----- 5. Training -----
# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=learning_rate)


# evaluate: average loss for the training data or the test data
def evaluate(data, num_batches=20):
    """Average loss over several random batches (the model is not updated)."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch(data)
            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            total += loss.item()
    return total / num_batches


# Training loop: one batch -> loss -> update the model
for step in range(1, steps + 1):
    model.train()
    x, y = get_batch(train_data)

    # logits: [B, T, vocab_size] -> [B*T, vocab_size], y: [B, T] -> [B*T]
    logits = model(x)
    loss = criterion(logits.view(-1, vocab_size), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 1 or step % 500 == 0:
        train_loss = evaluate(train_data)
        test_loss = evaluate(test_data)
        print(f"Step {step}/{steps}: train loss = {train_loss:.3f}, test loss = {test_loss:.3f}")

# Chat with the trained model
print("-" * 50)
print("Talk to the bot. Enter an empty line to finish.")
history = "\n"   # the conversation so far, in the same format as data/chat.txt
while True:
    user = input("USER: ")
    if user == "":
        break
    user = "".join([c for c in user if c in chars])  # remove the characters the bot does not know
    history += "USER: " + user + "\nBOT: "
    answer = reply(history)
    print("BOT: " + answer)
    history += answer + "\n"
