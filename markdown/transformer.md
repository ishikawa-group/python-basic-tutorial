# Transformer
* In this lecture, we will learn the basics of the **Transformer**, and generate text with it.
* The Transformer is a neural network architecture proposed in 2017 in the article "[Attention Is All You Need](https://arxiv.org/abs/1706.03762)".
* It is the basis of the large language models such as ChatGPT (GPT means *Generative Pre-trained Transformer*).
* Like GAN, it can generate something new. Here we generate text instead of images.
* **Before this page**, read [Neural networks](./neural_network.md) and [PyTorch](./pytorch.md). The GAN pages are not needed, but some parts are compared with them.
* In the [next page](./transformer_chatbot.md), the model of this page is made into a chatbot.

## Text generation
* A model that generates text is called a **language model**. What it does is simple: it **predicts the next character** from the text so far.
* By adding the predicted character to the text and predicting again, the text is generated one character at a time.

```
"Once upon a tim"   ──▶  Model  ──▶  "e"
"Once upon a time"  ──▶  Model  ──▶  ","
"Once upon a time," ──▶  Model  ──▶  " "
                                         ...
```

* The unit of the text given to the model is called a **token**. In this lecture a token is one character. In ChatGPT etc., a token is a part of a word.
* For the training, we only need the text. The answer (target) is the next character in the text, so we don't need to make the labels by ourselves.

```
Text:    O  n  c  e     u  p  o  n     a
Input:   O  n  c  e     u  p  o
Target:  n  c  e     u  p  o  n    (input shifted by one character)
```

## Building the program step by step
* In this page, we make the program of the text generation **little by little**.
* First, only the flow of the program is written, as comments (`textgen00.py`). Such a program is called a **skeleton**. It has five parts. Nothing happens when it is executed, because it has no code yet.

```{literalinclude} ../transformer/textgen00.py
:language: python
```

* Then the code is added below the comments of the skeleton, in four steps. The parts that are not written yet stay as comments.

| Step | Script | Parts that are written or changed | What you see |
|------|--------|-----------------------------------|--------------|
| 0 | `textgen00.py` | None (skeleton) | Nothing |
| 1 | `textgen01.py` | 1 and 2 (data) | Text converted to integers, pairs of input and target |
| 2 | `textgen02.py` | 3, 4, and 5 (the simplest model, generation, training) | Text generated before and after the training |
| 3 | `textgen03.py` | 3: replaced with self-attention | Lower loss |
| 4 | `textgen04.py` | 3: replaced with the Transformer | Text that looks like English |

* Steps 1 and 2 make a complete program with the simplest model. Steps 3 and 4 **only replace the model** (and change a few hyperparameters).
* In steps 1 and 2, a part named `Check` is also written, to see the result on the way.

### Preparation
* The text in `transformer/data/stories.txt` is used for the training. It contains about 1,400 short stories for small children (about 1.1 million characters), written with simple words.
  - The stories were taken from the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset (license: [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)) with `data/make_stories.py`.
* Step 4 takes about 6 minutes with CPU, and is much faster with GPU. In Google Colab, choose the GPU runtime **first** (see [Environment setup](./setup.md)). Changing the runtime later deletes the downloaded files.
* Then execute the scripts in the [transformer](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/transformer) directory (see [Running the scripts](./pytorch.md#running-the-scripts-of-the-following-pages)). In Google Colab:
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/transformer
  ```
* Your printed values and text will be different from this page.

## Step 1: Data
* First, we write the parts `1. Hyperparameters` and `2. Data` of the skeleton. We only prepare the data: read the text, convert it to integers, and make the pairs of input and target.
* A neural network cannot treat the characters directly, so they are converted in two steps.
  1. **Tokenization**: give an integer (ID) to each character. This is done in this step.
  2. **Embedding**: convert each ID to a vector. The vectors are learned during the training, so this is a part of the model (from step 2).
* Two hyperparameters are needed for the data. One batch has `batch_size` texts, each of which has `block_size` characters.
  - `torch.manual_seed(0)` fixes the random numbers, so that the same result is obtained when the script is executed again.
  - `device` is GPU when it is available.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "import torch"
:end-before: "# ----- 2. Data -----"
```

* The text file is read as one string. `chars` is the list of all the characters used in the text. `encode` converts a string to a list of integers (the position of each character in `chars`), and `decode` converts it back.
  - `set(text)` makes the set of the characters (without duplicates), and `sorted` sorts them.
  - `[chars.index(c) for c in string]` is a *list comprehension* (see [If, for, and while](./if_for.md)). It makes a list by repeating `chars.index(c)` for each character `c` in `string`.
  - `"".join(...)` connects a list of characters to one string.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "# ----- 2. Data -----"
:end-before: "# The whole text as integers"
```

* The whole text is converted to integers, and divided into the training data (the first 90%) and the test data (the last 10%). The test data is not used for the training, but for checking the model with the text it has not seen.
* `get_batch` picks up random parts of the text. The target `y` is the input `x` shifted by one character.
  - `torch.randint(n, (batch_size,))` makes `batch_size` random integers from 0 to n-1, which are used as the start positions.
  - `torch.stack` puts the list of tensors together into one tensor of [batch_size, block_size].

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "# The whole text as integers"
:end-before: "# ----- 3. Model -----"
```

* The parts 3-5 are still only the comments of the skeleton. After them, the `Check` part is written: we print the text, the result of the tokenization, and one batch.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run textgen01.py
  ```
* The following is printed (`cuda` is printed instead of `cpu` when GPU is used).

```{code-block} text
:class: wrap

Using device: cpu
Number of characters: 1100510
First 100 characters:
Once upon a time, in a warm and sunny place, there was a big pit. A little boy named Tom liked to pl
--------------------------------------------------
Number of kinds of the characters (vocab_size): 67
Characters: '\n !"\',-.12359:;?ABCDEFGHIJKLMNOPQRSTUVWYZabcdefghijklmnopqrstuvwxyz'
encode('Hello') -> [23, 45, 52, 52, 55]
decode([23, 45, 52, 52, 55]) -> Hello
--------------------------------------------------
Shape of x: torch.Size([64, 64]), shape of y: torch.Size([64, 64])
x[0] (first 8): [55, 1, 42, 45, 5, 1, 43, 41] = 'o be, ca'
y[0] (first 8): [1, 42, 45, 5, 1, 43, 41, 54] = ' be, can'
when the input is 'o', the next character is ' '
when the input is 'o ', the next character is 'b'
when the input is 'o b', the next character is 'e'
when the input is 'o be', the next character is ','
```

* The text has 67 kinds of characters, so each character becomes an integer from 0 to 66.
* One batch has 64 texts of 64 characters.
* There is a target at every position of the input, so the model learns to predict the next character from the first 1, 2, ..., 64 characters at the same time.

## Step 2: Minimal model, generation, and training
* Next, we write the three remaining parts: `3. Model`, `4. Generation` (the function to generate text), and `5. Training`. With this step, all the five parts are written.
* `from torch import nn` and `from torch.optim import Adam` are added at the top, and two hyperparameters for the training are added.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "steps = 3000"
:end-at: "learning_rate = 1e-2"
```

### Bigram model
* We start from the simplest model: it predicts the next character **from the current character only**. This is called the **bigram model** (a bigram is a pair of neighboring characters).
* The model is just a table of 67 x 67 numbers. The row of the current character gives the scores of the 67 characters for the next character. These scores are called **logits**.
* `nn.Embedding(vocab_size, vocab_size)` is used as the table: each character (ID) is converted to a vector of 67 numbers, and the vector is used as the scores as it is.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- 3. Model -----"
:end-before: "# ----- 4. Generation -----"
```

* In the comments of the scripts, `B` means the batch size and `T` means the text length. The model gives 67 scores at each of the 64 positions of the 64 texts: [64, 64] → [64, 64, 67].

### Generating text
* With a model, the text is generated as follows.
  1. Give the text so far to the model, and get the scores of the next character.
  2. Convert the scores to the probabilities by the softmax function.
  3. Choose one character according to the probabilities (`torch.multinomial`).
  4. Add it to the text, and go back to 1.
* The **softmax function** converts the scores to the probabilities: each score $z$ is converted to $e^z$, and divided by their sum so that the total is one. For example, the scores [2.0, 1.0, 0.1] become the probabilities [0.66, 0.24, 0.10]. A higher score gives a higher probability.
* Because the character is chosen randomly according to the probabilities, different text is generated every time.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- 4. Generation -----"
:end-before: "# ----- Check"
```

* `ids[:, -block_size:]` takes the last `block_size` characters of the text. (A negative index counts from the end: `a[-1]` is the last element of a list `a`.) The model takes at most `block_size` characters at once.
* `logits[:, -1, :]` takes the scores at the last position, which are the scores of the next character.
* `torch.cat` adds the chosen character to the end of the text.
* The text given first is called the **prompt**, and the generated text continues from it.
* To check it, 100 characters are generated **before the training**, from the prompt of a line break (`"\n"`).

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- Check"
:end-before: "# ----- 5. Training -----"
```

### Loss function
* Predicting the next character is a classification problem: the model chooses one from all the characters (67 kinds).
* The **cross entropy loss** is used for it. It is the extension of the binary cross entropy loss to many classes. In PyTorch, `nn.CrossEntropyLoss` is used.
* The loss is $-\ln p$, where $p$ is the probability that the model gives to the correct next character.
  - $p = 0.9$ (good prediction) → loss = $-\ln 0.9$ = 0.11
  - $p = 0.1$ (bad prediction) → loss = $-\ln 0.1$ = 2.30
* The target is given as the ID (integer) of the correct character.
* The softmax function is included in `nn.CrossEntropyLoss`, so the model outputs the scores before the softmax (logits).

### Training
* In each step of the training, one batch is given to the model, the loss between the output and the target is calculated, and the model is updated. This is the same as the training of the other neural networks.
* `nn.CrossEntropyLoss` takes the scores of the shape [number of data, number of classes], so the output and the target are reshaped with `view`: [64, 64, 67] → [4096, 67], and [64, 64] → [4096]. (`-1` in `view` means "calculate this size automatically".)
* `model.train()` and `model.eval()` switch the model between the training mode and the evaluation mode (see [PyTorch](./pytorch.md)).
* Every 500 steps, the function `evaluate` calculates the average loss for the training data and for the test data.
* After the training, 300 characters are generated with the same function.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- 5. Training -----"
```

* Execute the script. It takes about 15 seconds.
  ```
  %run textgen02.py
  ```
* The following is printed (the generated text is different in every environment).

```{code-block} text
:class: wrap

Using device: cpu
Text generated before the training:

:gJ!:U9H-OZL5SH;h2lji
vtGLmW
TVtoWQyK'"3x!9JrOnFH.ItGw;"fs5M9 NyEh1zpY2sk
Vn ;j3KFyji
sFLE"aqWTxay G
--------------------------------------------------
Step 1/3000: train loss = 4.709, test loss = 4.714
Step 500/3000: train loss = 2.360, test loss = 2.356
Step 1000/3000: train loss = 2.295, test loss = 2.297
Step 1500/3000: train loss = 2.291, test loss = 2.290
Step 2000/3000: train loss = 2.282, test loss = 2.289
Step 2500/3000: train loss = 2.279, test loss = 2.288
Step 3000/3000: train loss = 2.286, test loss = 2.287
--------------------------------------------------
Text generated after the training:

On ende Luner d anorinesor. d r. wand mplllirewe, bNoute he, s tedis. yes th they haly loorig t sinoong br anothery tidane hed?" ane fan ted ne oga ow bid The l.

Ameysis anke wal?"
Wharbin. f giry toonga y t, d lpund fan fthe Splor averbe Tid as tollindacknd Thealousogaix tad. aik. ttoutotied, t be
```

* Before the training, the model gives random scores, so the generated text is just a row of random characters.
* At the first step the loss is about 4.7. If the model gave the same probability 1/67 to all the characters, the loss would be $-\ln(1/67) = \ln 67 = 4.20$. The untrained model gives random scores, so the loss is a little larger than that: it knows nothing yet.
* The loss decreases to about 2.3, and does not become lower than that, because the model looks at one character only.
* The text generated after the training still has almost no words, but it is clearly different from that before the training: the frequent pairs of characters such as "th" and "he" appear, and the lengths of the "words" are similar to those of English.
* Now we have a complete program: data → model → generation → training. In the following steps, we improve the model only.

## Step 3: Self-attention
* To predict the next character, the model should look at the characters before it. For example, after "Once upon a ti" the next character is probably "m", but we cannot know it from the last "i" only.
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
* Therefore the weights for the later characters are made zero. This is called the **mask**.

```
                looks at
             O    n    c    e
        O  [ 1    0    0    0 ]     "O" can look at "O" only
        n  [ 1    1    0    0 ]     "n" can look at "O" and "n"
        c  [ 1    1    1    0 ]
        e  [ 1    1    1    1 ]     "e" can look at all the characters before it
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

* `@` is the matrix product. `k.transpose(-2, -1)` swaps the last two axes, i.e. it is $K^T$. So `q @ k.transpose(-2, -1)` calculates the dot products of all the pairs of the query and the key: [1, 4, 8] @ [1, 8, 4] → [1, 4, 4].
* Dividing by $\sqrt{C}$ keeps the values from becoming too large.
* For the mask, the scores of the later characters are set to $-\infty$ (`float("-inf")`) **before** the softmax. Since $e^{-\infty} = 0$, their weights become 0 after the softmax, and each row still sums to one.
* `dim=-1` means the last axis, i.e. the softmax is calculated for each row. (Negative numbers count the axes from the last.)
* The printed weights are as follows. Each row sums to one, and the weights for the later characters are zero. (`grad_fn=...` means that the tensor can be used to calculate the gradients. You can ignore it.)

```
tensor([[1.0000, 0.0000, 0.0000, 0.0000],
        [0.4312, 0.5688, 0.0000, 0.0000],
        [0.3140, 0.3343, 0.3517, 0.0000],
        [0.2107, 0.2887, 0.1980, 0.3026]], grad_fn=<SelectBackward0>)
```

### Position embedding
* The attention is a weighted sum, so it does not know where each character is in the text: the sum does not change when the order of the characters is changed.
* Therefore the information of the position (0, 1, 2, ...) is also converted to a vector and added to the vector of the character. This is called the **position embedding**.

```
x = token_embedding(character) + position_embedding(position)
```

### Code
* The hyperparameters are as follows. `embed_dim` is the size of the vector of each character. The learning rate is made smaller than that of step 2, because the model becomes larger.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: "# ----- 1. Hyperparameters -----"
:end-before: "# Use GPU"
```

* `import math` is added at the top (for `math.sqrt`).
* The `3. Model` part is replaced with the following. The `SelfAttention` class is the same calculation as the example above.
  - The argument `head_size` is the size of the query, key, and value vectors. In this step it is the same as `embed_dim` (`SelfAttention(embed_dim)`); in step 4 it becomes smaller.
* In `AttentionModel`, each character is converted to a vector of size `embed_dim` (not to the scores as in the bigram model), and the vector of its position is added. After the self-attention, the last linear layer (`output`) converts the vectors to the scores of the next character.
* `p.numel()` is the number of values in the parameter `p`, so the printed sum is the number of all the parameters of the model.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: "# ----- 3. Model -----"
:end-before: "# ----- 4. Generation -----"
```

* The other parts are the same as step 2, except that the check (the text before the training) is removed. Execute the script. It takes about 40 seconds with CPU.
  ```
  %run textgen03.py
  ```
* The following is printed.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 74947
Step 1/3000: train loss = 4.185, test loss = 4.188
Step 500/3000: train loss = 2.139, test loss = 2.145
Step 1000/3000: train loss = 2.057, test loss = 2.060
Step 1500/3000: train loss = 2.030, test loss = 2.038
Step 2000/3000: train loss = 2.021, test loss = 2.022
Step 2500/3000: train loss = 2.019, test loss = 2.006
Step 3000/3000: train loss = 2.008, test loss = 2.019
--------------------------------------------------
Text generated after the training:

Once. I was lifle wes permy gont torowther, Asid thep lakn't the so ay sin, hand ase red torun! Thery lowwa it thenda fur Ms awas itth therey.

Onecu tool. The abew atins w Oned,t as nokle. He cap all reat thof me and the the biak he to the srat wasiman ther. He hecatruge her tle bugre toertery ws o
```

* The loss becomes lower than that of step 2 (test loss: 2.29 → 2.02), because each character can now look at the characters before it.
* The generated text is still far from English, but some short words such as "was", "the", "and", and "her" start to appear.
* However, the attention is used only once, and its result is directly converted to the scores by one linear layer. This is too simple to use the collected information well.

## Step 4: Transformer
* Finally, we extend the model of step 3 to the Transformer, by adding the following.

### Multi-head attention
* In practice, several attentions are calculated in parallel and their results are put together. Each of them is called a **head**, and this is called **multi-head attention**.
* Each head can look at the text from a different viewpoint.

### Transformer block
* The Transformer is made by stacking the **Transformer blocks**. One block consists of two parts.
  1. **Self-attention**: collects the information from the other characters
  2. **MLP** (multi-layer perceptron): processes the collected information at each character

* The following two techniques are used to make the training of the deep network stable.
  - **Skip connection**: the input is added to the output (`x = x + ...`). It has the same purpose as the skip connection in the U-Net, but in the U-Net the input was concatenated (`torch.cat`) instead of added.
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

* **Dropout** is also used after the self-attention and the MLP (see [Dropout](./neural_network_cnn.md#dropout)).

### Whole model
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

### Code
* Three hyperparameters are added.

```{literalinclude} ../transformer/textgen04.py
:language: python
:start-at: "num_heads = 4"
:end-at: "dropout = 0.1"
```

* The `SelfAttention` class is the same as step 3. The new `MultiHeadAttention` class has `num_heads` of them, each with vectors of size `embed_dim // num_heads` (= 128 // 4 = 32). Their outputs ([B, T, 32] each) are connected with `torch.cat` into [B, T, 128] and passed to a linear layer (`proj`).
  - `nn.ModuleList` is a list of layers. A normal Python list cannot be used here, because PyTorch would not find (and not train) the parameters of the layers in it.

```{literalinclude} ../transformer/textgen04.py
:language: python
:pyobject: MultiHeadAttention
```

* The `Block` class is the Transformer block in the above figure. The MLP has two linear layers; the hidden layer is 4 times larger than `embed_dim` (512), as in the original Transformer.

```{literalinclude} ../transformer/textgen04.py
:language: python
:pyobject: Block
```

* The `Transformer` class is the whole model. Compared with `AttentionModel` of step 3, the self-attention is replaced with `num_layers` blocks, and the layer normalization is added before the last linear layer.
  - `nn.ModuleList` is the list of layers (see `MultiHeadAttention` above). In `forward`, the blocks are applied one by one.

```{literalinclude} ../transformer/textgen04.py
:language: python
:start-at: "class Transformer(nn.Module):"
:end-before: "# ----- 4. Generation -----"
```

* The other parts are the same as step 3 (500 characters are generated instead of 300). Execute the script. It takes about 6 minutes with CPU, and is much faster with GPU.
  ```
  %run textgen04.py
  ```
* The following is printed.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 620483
Step 1/3000: train loss = 3.921, test loss = 3.922
Step 500/3000: train loss = 1.446, test loss = 1.479
Step 1000/3000: train loss = 1.231, test loss = 1.269
Step 1500/3000: train loss = 1.129, test loss = 1.169
Step 2000/3000: train loss = 1.072, test loss = 1.151
Step 2500/3000: train loss = 1.045, test loss = 1.110
Step 3000/3000: train loss = 1.005, test loss = 1.084
--------------------------------------------------
Text generated after the training:


Once upon a time things. One day, there was a longlace of a pond of a box. The fat took a rock boy. The dog was very happy and said, "You're playing. I can give the true and her form to dim. I am Tandy taning good bite. The old them. The calerar and said fancy laughed. Tim laughed and careful. Tom did not want to him, she would reple invite turn drove if I is good dry. But But, they thought Yevi would clap content. Zoom. Grandmy played for their back!"
The cat smiled and looked for her mom. Tim
```

* The loss becomes much lower. The text starts with "Once upon a time" like the stories, names such as Tim and Tom appear, and most of the words are correct English words. However, the sentences often have no meaning, and some words are wrong (e.g. "longlace" and "calerar").
* The results of the three models are summarized as follows. Only the `3. Model` part of the program is different among them.

| Step | Model | Number of parameters | Test loss |
|------|-------|----------------------|-----------|
| 2 | Bigram model | 4,489 | 2.29 |
| 3 | Self-attention (once) | 74,947 | 2.02 |
| 4 | Transformer | 620,483 | 1.08 |

* Note that the model has only about 0.6 million parameters and learned from the text of 1 MB. The large language models have billions of parameters or more and learn from far larger text, but the basic mechanism is the same.

## Summary

**Key points:**
- **Language model**: predicts the next token from the text so far; the text is generated by repeating it
- **Tokenization and embedding**: characters → integers → vectors
- **Self-attention**: each character collects the information from the earlier characters
- **Transformer**: stack of the blocks of the self-attention and the MLP
- The program was made in the order of data → minimal model → generation → training, and then only the model was improved

### Things to try
* Change `prompt` in the last line of `textgen04.py` to some words (e.g. `prompt="One day, a little dog"`), and see how the text continues. Only the characters contained in the training text can be used.
* Change `steps`, `embed_dim`, `num_heads`, or `num_layers` in `textgen04.py`, and see how the loss and the generated text change.
* Remove `+ self.position_embedding(position)` in `textgen03.py`. The loss becomes close to that of step 2, which shows that the order of the characters is important.

### Next
* In the [next page](./transformer_chatbot.md), the Transformer of step 4 is trained with conversations, and becomes a chatbot.
