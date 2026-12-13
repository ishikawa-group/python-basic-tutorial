# Text generation, step 6: the Transformer of step 5 is trained with conversations, and used as a chatbot
import math
import torch
from torch import nn
from torch.optim import Adam

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
batch_size = 64        # Number of texts in one batch
block_size = 128       # Length of each text (number of characters): longer, to remember the conversation
steps = 3000           # Number of training steps (one batch is used in one step)
learning_rate = 2e-3   # larger than step 5, so that the bot learns to copy the names faster
embed_dim = 128        # Size of the vector expressing each character
num_heads = 4          # Number of heads in the self-attention
num_layers = 3         # Number of Transformer blocks
dropout = 0.1          # Ratio of the values set to zero randomly during the training

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Data -----
# Simple conversations made by data/make_chat.py (about 1 million characters)
with open("data/chat.txt", "r", encoding="utf-8") as f:  # path from the "transformer" directory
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


# ----- 3. Model -----
class SelfAttention(nn.Module):
    """Multi-head self-attention.

    Each character collects information from the earlier characters.
    The mask prevents looking at the later characters (the answer to predict).
    """

    def __init__(self):
        super().__init__()
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

        # Lower triangular matrix of 1: position t can look at positions 0, ..., t only.
        # register_buffer: a tensor that is not trained but moves with model.to(device)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape  # batch size, text length, embed_dim
        H = num_heads

        # Split into heads: [B, T, C] -> [B, H, T, C/H]
        q = self.query(x).view(B, T, H, C // H).transpose(1, 2)
        k = self.key(x).view(B, T, H, C // H).transpose(1, 2)
        v = self.value(x).view(B, T, H, C // H).transpose(1, 2)

        # Attention weights: how much each position looks at the other positions
        weight = q @ k.transpose(-2, -1) / math.sqrt(C // H)                # [B, H, T, T]
        weight = weight.masked_fill(self.mask[:T, :T] == 0, float("-inf"))  # hide the later positions
        weight = torch.softmax(weight, dim=-1)                              # each row sums to 1

        # Weighted sum of the values
        out = weight @ v                                # [B, H, T, C/H]
        out = out.transpose(1, 2).reshape(B, T, C)      # put the heads together: [B, T, C]
        return self.proj(out)


class Block(nn.Module):
    """Transformer block: self-attention + MLP, each with a skip connection."""

    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = SelfAttention()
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
        blocks = []
        for _ in range(num_layers):
            blocks.append(Block())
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


model = Transformer().to(device)
print(f"Number of parameters: {sum([p.numel() for p in model.parameters()])}")

# ----- 4. Training -----
criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=learning_rate)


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

# ----- 5. Chat -----
def reply(history):
    """Generate the answer of the bot: the next characters until the end of the line."""
    model.eval()
    idx = torch.tensor([tokenizer.encode(history)], device=device)  # [1, T]
    answer = []

    with torch.no_grad():
        for _ in range(100):                         # 100 characters at most
            logits = model(idx[:, -block_size:])     # use the last block_size characters
            logits = logits[:, -1, :]                # scores of the next character
            next_id = torch.argmax(logits, dim=-1, keepdim=True)  # choose the character with the highest score
            if tokenizer.decode([next_id.item()]) == "\n":
                break                                # the answer ends at the end of the line
            idx = torch.cat([idx, next_id], dim=1)   # add it to the text
            answer.append(next_id.item())

    return tokenizer.decode(answer)


print("-" * 50)
print("Talk to the bot. Enter an empty line to finish.")
history = "\n"   # the conversation so far, in the same format as data/chat.txt
while True:
    user = input("USER: ")
    if user == "":
        break
    user = "".join([c for c in user if c in tokenizer.chars])  # remove the characters the bot does not know
    history += "USER: " + user + "\nBOT: "
    answer = reply(history)
    print("BOT: " + answer)
    history += answer + "\n"
