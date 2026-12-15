# Text generation, step 2: step 1 + minimal model, generation, and training
import torch
from torch import nn
from torch.optim import Adam

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
# Values we choose by ourselves (size of one batch, length of the text, ...)
batch_size = 64        # Number of texts in one batch
block_size = 64        # Length of each text (number of characters)
steps = 3000           # Number of training steps (one batch is used in one step)
learning_rate = 1e-2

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
class BigramModel(nn.Module):
    """Predict the next character from the current character only.

    The model is just a table of [vocab_size, vocab_size]:
    the row of the current character gives the scores (logits) of the next character.
    """

    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, ids):
        # ids: [B, T] (IDs of the characters) -> logits: [B, T, vocab_size]
        return self.table(ids)


model = BigramModel().to(device)

# ----- 4. Generation -----
# generate: make text by predicting the next character again and again
def generate(prompt, length):
    """Generate text by predicting the next character again and again."""
    model.eval()
    ids = torch.tensor([encode(prompt)], device=device)  # [1, T]

    with torch.no_grad():
        for _ in range(length):
            logits = model(ids[:, -block_size:])     # use the last block_size characters
            logits = logits[:, -1, :]                # scores of the next character
            probs = torch.softmax(logits, dim=-1)    # scores -> probabilities
            next_id = torch.multinomial(probs, num_samples=1)  # choose one according to the probabilities
            ids = torch.cat([ids, next_id], dim=1)   # add it to the text

    return decode(ids[0].tolist())


# ----- Check: text generated before the training -----
print("Text generated before the training:")
print(generate(prompt="\n", length=100))
print("-" * 50)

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

# Text generated after the training
print("-" * 50)
print("Text generated after the training:")
print(generate(prompt="\n", length=300))
