# Transformer
* In this lecture, we will learn the basics of the **Transformer**, and generate text with it.
* The Transformer is a neural network architecture proposed in 2017 in the article "Attention Is All You Need".
* It is the basis of the large language models such as ChatGPT (GPT means *Generative Pre-trained Transformer*).
* Like GAN, it can generate something new. Here we generate text instead of images.

## Text generation
* A model that generates text is called a **language model**. What it does is simple: it **predicts the next character** from the text so far.
* By adding the predicted character to the text and predicting again, the text is generated one character by one.

```
"To be, or not to b"   ──▶  Model  ──▶  "e"
"To be, or not to be"  ──▶  Model  ──▶  ","
"To be, or not to be," ──▶  Model  ──▶  " "
                                         ...
```

* The unit of the text given to the model is called a **token**. In this lecture a token is one character. In ChatGPT etc., a token is a part of a word.
* For the training, we only need the text. The answer (target) is the next character in the text, so we don't need to make the labels by ourselves.

```
Text:    F  i  r  s  t     C  i  t  i  z  e  n
Input:   F  i  r  s  t     C  i  t
Target:  i  r  s  t     C  i  t  i    (input shifted by one character)
```

## From characters to vectors
* A neural network cannot treat the characters directly, so we convert them in two steps.
  1. **Tokenization**: give an integer (ID) to each character.
  2. **Embedding**: convert each ID to a vector. The vectors are learned during the training. In PyTorch, `nn.Embedding` is used.

* Very small example:

```python
import torch
from torch import nn

text = "hello world"
chars = sorted(set(text))               # characters used in the text
print(chars)                            # [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']

ids = [chars.index(c) for c in text]    # tokenization
print(ids)                              # [3, 2, 4, 4, 5, 0, 7, 5, 6, 4, 1]

embedding = nn.Embedding(len(chars), 4)  # each character becomes a vector of size 4
x = embedding(torch.tensor(ids))
print(x.shape)                          # torch.Size([11, 4])
```

## Attention
* To predict the next character, the model should look at the characters before it. For example, after "First Citi" the next character is probably "z", but we cannot know it from the last "i" only.
* **Attention** is the mechanism for it: each character collects the information from the other characters, and how much it looks at each character is learned.
* When the characters of a text look at each other in the same text, it is called **self-attention**.

### Query, key, and value
* From the vector of each character, three vectors are made by linear layers.

| Vector | Role |
|--------|------|
| **Query** ($Q$) | What this character is looking for |
| **Key** ($K$) | What this character has |
| **Value** ($V$) | The information this character gives to the others |

* When the query of a character matches the key of another character (i.e. their dot product is large), the weight between them becomes large. The output is the weighted sum of the values.

$$
{\rm Attention}(Q, K, V) = {\rm softmax}\left(\frac{QK^T}{\sqrt{d}}\right)V
$$

* Here $d$ is the size of the vectors. The softmax function makes the weights positive and their sum one.

### Mask
* When predicting the next character, the model must not look at the characters after it, because they are the answer.
* Therefore the weights for the later characters are set to zero. This is called the **mask**.

```
                looks at
             F    i    r    s
        F  [ 1    0    0    0 ]     "F" can look at "F" only
        i  [ 1    1    0    0 ]     "i" can look at "F" and "i"
        r  [ 1    1    1    0 ]
        s  [ 1    1    1    1 ]     "s" can look at all the characters before it
```

### Example
* Self-attention can be written in a few lines.

```python
import math
import torch
from torch import nn

torch.manual_seed(0)

T, C = 4, 8                # text length, size of the vector
x = torch.randn(1, T, C)   # vectors of 4 characters: [Batch, Text length, Vector size]

query = nn.Linear(C, C)
key = nn.Linear(C, C)
value = nn.Linear(C, C)
q, k, v = query(x), key(x), value(x)

# attention weights: [1, T, T]
weight = q @ k.transpose(-2, -1) / math.sqrt(C)

# mask: position t can look at positions 0, ..., t only
mask = torch.tril(torch.ones(T, T))
weight = weight.masked_fill(mask == 0, float("-inf"))
weight = torch.softmax(weight, dim=-1)

out = weight @ v           # weighted sum of the values: [1, T, C]

print(weight[0])
print(out.shape)           # torch.Size([1, 4, 8])
```

* The printed weights are as follows. Each row sums to one, and the weights for the later characters are zero.

```
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.4312, 0.5688, 0.0000, 0.0000],
        [0.3140, 0.3343, 0.3517, 0.0000],
        [0.2107, 0.2887, 0.1980, 0.3026]], grad_fn=<SelectBackward0>)
```

### Multi-head attention
* In practice, several attentions are calculated in parallel and their results are put together. Each of them is called a **head**, and this is called **multi-head attention**.
* Each head can look at the text from a different viewpoint.

## Position embedding
* The attention is a weighted sum, so it does not know where each character is in the text: the sum does not change when the order of the characters is changed.
* Therefore the information of the position (0, 1, 2, ...) is also converted to a vector and added to the vector of the character. This is called the **position embedding**.

```
x = token_embedding(character) + position_embedding(position)
```

## Transformer block
* The Transformer is made by stacking the **Transformer blocks**. One block consists of two parts.
  1. **Self-attention**: collects the information from the other characters
  2. **MLP** (multi-layer perceptron): processes the collected information at each character

* The following two techniques are used to make the training of the deep network stable.
  - **Skip connection**: the input is added to the output. It is similar to the skip connection in the U-Net.
  - **Layer normalization**: normalizes the vector of each character to have mean=0 and variance=1. It is similar to the batch normalization, but the mini-batch is not used for the normalization.

```
        Input
          │
          ├──────────────┐
          ▼              │
   Layer normalization   │
          ▼              │  Skip connection
    Self-attention       │
          ▼              │
         (+)◀────────────┘
          │
          ├──────────────┐
          ▼              │
   Layer normalization   │
          ▼              │  Skip connection
         MLP             │
          ▼              │
         (+)◀────────────┘
          │
        Output
```

## Whole model
* The whole model is as follows. This type of model is called the *GPT-like* (or *decoder-only*) Transformer.

```
   Characters (IDs)                 [Batch, Text length]
          │
          ▼
   Token embedding + Position embedding
          │                         [Batch, Text length, Vector size]
          ▼
   Transformer block  ┐
          ▼           │ repeated several times
   Transformer block  ┘
          │
          ▼
   Layer normalization
          ▼
   Linear layer
          │                         [Batch, Text length, Number of characters]
          ▼
   Scores (logits) of the next character at each position
```

### Loss function
* Predicting the next character is the classification problem: choose one from all the characters (65 kinds in the example below).
* The **cross entropy loss** is used for it, which is the extension of the binary cross entropy loss to many classes. In PyTorch, `nn.CrossEntropyLoss` is used.
* The softmax function is included in `nn.CrossEntropyLoss`, so the model outputs the scores before the softmax (logits).

### Generating text
* After the training, the text is generated as follows.
  1. Give the text so far to the model, and get the scores of the next character.
  2. Convert the scores to the probabilities by the softmax function.
  3. Choose one character according to the probabilities (`torch.multinomial`).
  4. Add it to the text, and go back to 1.
* Because the character is chosen randomly according to the probabilities, different text is generated every time.

## Comparison with GAN

| | GAN | Transformer (language model) |
|---|-----|------------------------------|
| **Generates** | Image (all the pixels at once) | Text (one token by one) |
| **Networks** | Two (Generator and Discriminator) | One |
| **Training** | Two networks compete | Predict the next token |
| **Loss** | BCE (+ L1) | Cross entropy |
| **Randomness** | Random noise as the input | Random choice of the next token |

## Example scripts
* The scripts are in the [transformer](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/transformer) directory of the repository of this tutorial.
* They become more advanced step by step:

| Script | Model | What it does |
|--------|-------|--------------|
| `textgen01.py` | - | Prepares the data: tokenization and pairs of input and target (no training) |
| `textgen02.py` | Bigram model (a table only) | Predicts the next character from the current character only |
| `textgen03.py` | Transformer | Predicts the next character by looking at the last 64 characters |

* The text in `transformer/data/shakespeare.txt` is used for the training. It contains about 1.1 million characters from the plays of Shakespeare ([source](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)).
* To run them in Google Colab, download the repository and execute the script in the `transformer` directory. Do the following in a code cell.
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/transformer
  %run textgen03.py
  ```
* When you have already downloaded the repository, move to the directory by `%cd /content/python-basic-tutorial/transformer`.
* The training is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
* On your own computer, do the following in the terminal.
  ```bash
  cd python-basic-tutorial/transformer
  python textgen03.py
  ```

### Results
* The bigram model (`textgen02.py`) looks at one character only, so the loss does not become lower than about 2.5. The generated text looks like a row of random characters.

```
Step 3000/3000: train loss = 2.466, test loss = 2.487
--------------------------------------------------

ATherewhe whebur terand the ar fofobaliveschur GLI'tur ndal IZAr's He, nslasid, prutoue ns
Wimushathand iromelXELO, thm t CKI ly, th to s, ord 'd, ginthe horn.

LULas
Ase t t.
IEELO:
Bulgsound, the'sed shouirarethifey ronofe g:
```

* With the Transformer (`textgen03.py`), the loss becomes much lower. The model has learned the format of the play (a name of the character, a colon, and the lines), and many of the words are correct English words, although the text has no meaning.

```
Step 1/3000: train loss = 3.971, test loss = 3.981
Step 500/3000: train loss = 1.882, test loss = 1.980
Step 1000/3000: train loss = 1.640, test loss = 1.793
Step 1500/3000: train loss = 1.535, test loss = 1.714
Step 2000/3000: train loss = 1.494, test loss = 1.676
Step 2500/3000: train loss = 1.437, test loss = 1.638
Step 3000/3000: train loss = 1.415, test loss = 1.636
--------------------------------------------------

MENENIUS:
Opor well, here madle sorrowfore you, sir,
For wanty be heart and corse. O, you came fight the down:
Ere it like me, a love one that our lead, in things.
Now, thesee ear them, in his sin
The twenty Londor: telse, when to charity!
Duke they at you.
```

* The above results were obtained with CPU (it took about 6 minutes for `textgen03.py`). The generated text is different every time and in every environment.
* Note that the model has only about 0.6 million parameters and learned from the text of 1 MB. The large language models have more than billions of parameters and learn from far larger text, but the basic mechanism is the same.

### Things to try
* Change `prompt` in the last line to some words (e.g. `prompt="ROMEO:"`), and see how the text continues. Only the characters contained in the training text can be used.
* Change `steps`, `embed_dim`, `num_heads`, or `num_layers` in `textgen03.py`, and see how the loss and the generated text change.
* Change `block_size` to a small value (e.g. 4). The model can look at fewer characters, so the text becomes poor.
* Replace `data/shakespeare.txt` with other text you like.
