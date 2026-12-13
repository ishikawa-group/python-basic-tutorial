# Text generation, step 3: step 2 + training (complete program with the minimal model)
import torch
from torch import nn
from torch.optim import Adam

torch.manual_seed(0)

# ----- 1. Hyperparameters -----
batch_size = 64        # Number of texts in one batch
block_size = 64        # Length of each text (number of characters)
steps = 3000           # Number of training steps (one batch is used in one step)
learning_rate = 1e-2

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


# ----- 3. Model -----
class BigramModel(nn.Module):
    """Predict the next character from the current character only.

    The model is just a table of [vocab_size, vocab_size]:
    the row of the current character gives the scores (logits) of the next character.
    """

    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx):
        # idx: [B, T] (integers) -> logits: [B, T, vocab_size]
        return self.table(idx)


model = BigramModel().to(device)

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

# ----- 5. Generation -----
def generate(prompt, length):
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


print("-" * 50)
print(generate(prompt="\n", length=300))
