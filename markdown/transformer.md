# Transformer
* In this lecture, we will learn the basics of the **Transformer**, and generate text with it.
* The Transformer is a neural network architecture proposed in 2017 in the article "Attention Is All You Need".
* It is the basis of the large language models such as ChatGPT (GPT means *Generative Pre-trained Transformer*).
* Like GAN, it can generate something new. Here we generate text instead of images.
* **Before this page**, read [PyTorch](./pytorch.md). Some parts are compared with the GAN pages.

## Text generation
* A model that generates text is called a **language model**. What it does is simple: it **predicts the next character** from the text so far.
* By adding the predicted character to the text and predicting again, the text is generated one character by one.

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
* In this page, we make the program of the text generation **little by little**, in five steps. In step 6, the program is changed to a chatbot.
* The script of each step can be executed by itself, so you can see what each part does before going to the next step.

| Step | Script | What is added | What you see |
|------|--------|---------------|--------------|
| 1 | `textgen01.py` | Data | Text converted to integers, pairs of input and target |
| 2 | `textgen02.py` | Minimal model and generation | Text generated before the training (random characters) |
| 3 | `textgen03.py` | Training | Text generated after the training |
| 4 | `textgen04.py` | Self-attention (in the model) | Lower loss |
| 5 | `textgen05.py` | Transformer blocks (in the model) | Text that looks like English |
| 6 | `textgen06.py` | Conversations (as the data), chat (instead of generation) | A conversation with the bot |

* The complete program has the following five parts.

```
1. Hyperparameters    <- each step adds what it needs
2. Data               <- Step 1
3. Model              <- Step 2 (minimal model), improved in Steps 4 and 5
4. Training           <- Step 3
5. Generation         <- Step 2
```

* In steps 1-3, we make a complete program with the simplest model: it has all the five parts and already generates text.
* In steps 4 and 5, **only the model is replaced** with a better one. The other parts are the same, except for a few hyperparameters.
* The scripts of steps 1 and 2 end with a short part named `Check`, which shows the result of that step. It is replaced in the next step.
* Each script is the previous one plus the new part, so only the new part is shown in this page. The whole scripts are in the [transformer](https://github.com/ishikawa-group/python-basic-tutorial/tree/main/transformer) directory of the repository.
* The code from the scripts does not work when only it is pasted into a code cell. Execute the whole script with `%run` as shown below. (The two small examples in this page can be executed by themselves.)

### Preparation
* The text in `transformer/data/stories.txt` is used for the training. It contains about 1,400 short stories for small children (about 1.1 million characters), written with simple words.
  - The stories were taken from the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset (license: [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)) with `data/make_stories.py`.
* To run the scripts in Google Colab, download the repository and move to the `transformer` directory. Do the following in a code cell.
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/transformer
  ```
* When you have already downloaded the repository, move to the directory by `%cd /content/python-basic-tutorial/transformer`.
* The training in steps 4-6 is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
* The times written in this page were measured with a CPU of 4 cores. The CPU of Google Colab may be slower.
* On your own computer, do the following in the terminal, and execute the scripts like `python textgen01.py`.
  ```bash
  git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  cd python-basic-tutorial
  pip install -r requirements.txt
  cd transformer
  ```

## Step 1: Data
* First, we only prepare the data: read the text, convert it to integers, and make the pairs of input and target.

### From characters to vectors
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

* Python notes:
  - `set(text)` makes the set of the characters (without duplicates), and `sorted` sorts them.
  - `[chars.index(c) for c in text]` is a *list comprehension* (see [If, for, and while](./if_for.md)). It makes a list by repeating `chars.index(c)` for each character `c` in `text`. `chars.index(c)` is the position of `c` in `chars`.
* The tokenization is done in this step. The embedding is a part of the model, so it appears from step 2.

### Code
* Two hyperparameters are needed for the data. One batch has `batch_size` texts, each of which has `block_size` characters.
* `torch.manual_seed(0)` fixes the random numbers, so that the same result is obtained when the script is executed again.
* `device` is GPU when it is available.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "import torch"
:end-before: "# ----- 2. Data -----"
```

* The text file is read as one string. The `Tokenizer` class has the table of all the characters used in the text, and converts a string to a list of integers (`encode`) and back (`decode`).
  - `"".join(...)` connects a list of characters to one string.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "# ----- 2. Data -----"
:end-before: "tokenizer = Tokenizer(text)"
```

* The whole text is converted to integers, and divided into the training data (the first 90%) and the test data (the last 10%). The test data is not used for the training, but for checking the model with the text it has not seen.
* `get_batch` picks up random parts of the text. The target `y` is the input `x` shifted by one character.
  - `torch.randint(n, (batch_size,))` makes `batch_size` random integers from 0 to n-1, which are used as the start positions.
  - `torch.stack` puts the list of tensors together into one tensor of [batch_size, block_size].

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "tokenizer = Tokenizer(text)"
:end-before: "# ----- Check"
```

* To check them, we print the text, the result of the tokenization, and one batch.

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
Characters: ['\n', ' ', '!', '"', "'", ',', '-', '.', '1', '2', '3', '5', '9', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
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
when the input is 'o be,', the next character is ' '
when the input is 'o be, ', the next character is 'c'
when the input is 'o be, c', the next character is 'a'
when the input is 'o be, ca', the next character is 'n'
```

* The text has 67 kinds of characters, so each character becomes an integer from 0 to 66.
* One batch has 64 texts of 64 characters.
* There is a target at every position of the input, so the model learns to predict the next character from the first 1, 2, ..., 64 characters at the same time.

## Step 2: Minimal model and generation
* Next, we add a model and the function to generate text. The model is not trained yet in this step.
* `from torch import nn` is added at the top.

### Bigram model
* We start from the simplest model: it predicts the next character **from the current character only**. This is called the **bigram model** (a bigram is a pair of neighboring characters).
* The model is just a table of 67 x 67 numbers. The row of the current character gives the scores of the 67 characters for the next character. These scores are called **logits**.
* `nn.Embedding(vocab_size, vocab_size)` is used as the table: each character (ID) is converted to a vector of 67 numbers, and the vector is used as the scores as it is.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- 3. Model -----"
:end-before: "# ----- 5. Generation -----"
```

* In the comments of the scripts, `B` means the batch size and `T` means the text length.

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
:start-at: "# ----- 5. Generation -----"
:end-before: "# ----- Check"
```

* `idx[:, -block_size:]` takes the last `block_size` characters of the text. (A negative index counts from the end: `a[-1]` is the last element of a list `a`.) The model takes at most `block_size` characters at once.
* `logits[:, -1, :]` takes the scores at the last position, which are the scores of the next character.
* `torch.cat` adds the chosen character to the end of the text.
* The text given first is called the **prompt**, and the generated text continues from it.
* To check them, we give one batch to the model, and generate 300 characters from the prompt of a line break (`"\n"`).

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- Check"
```

* Execute the script.
  ```
  %run textgen02.py
  ```
* The following is printed.

```{code-block} text
:class: wrap

Using device: cpu
Shape of the input: torch.Size([64, 64])
Shape of the output: torch.Size([64, 64, 67])
--------------------------------------------------

s?u9tg,a-BHfAr-9tZNCq5MTv!;-jaaMgR
RYHe!Vgt-yrp1b xqaC o;zw UyTovcRSId2nbDNUiO2upq-STr!
oWyKJq"Q;ga1!""zenIw;.pYw"wSaJvGOz.PUwuTYH;"3eFyv3w,!tHSvdtwG1
MTYQ?J9trUIJcarJ,:Hv!:WPo G:suTiePBHSYb
MgOBruPBpB;'!Vw1JctfWTLwH-'D.qbyiCg.2BhWr3eP-OJw.AH;u
g--JN.pPeV;qq"iUpYquYynGjyWwOJNNwrLIdYOAL5tmzItNoun2B'"
```

* The model gives 67 scores at each of the 64 positions of the 64 texts.
* The model is **not trained yet**, so the generated text is just a row of random characters.

## Step 3: Training
* Then we train the model. With this step, the program has all the five parts.

### Loss function
* Predicting the next character is the classification problem: choose one from all the characters (67 kinds).
* The **cross entropy loss** is used for it, which is the extension of the binary cross entropy loss to many classes. In PyTorch, `nn.CrossEntropyLoss` is used.
* The loss is $-\ln p$, where $p$ is the probability that the model gives to the correct next character.
  - $p = 0.9$ (good prediction) → loss = $-\ln 0.9$ = 0.11
  - $p = 0.1$ (bad prediction) → loss = $-\ln 0.1$ = 2.30
* The target is given as the ID (integer) of the correct character.
* The softmax function is included in `nn.CrossEntropyLoss`, so the model outputs the scores before the softmax (logits).

### Code
* `from torch.optim import Adam` is added at the top, and two hyperparameters for the training are added.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: "steps = 3000"
:end-at: "learning_rate = 1e-2"
```

* In each step of the training, one batch is given to the model, the loss between the output and the target is calculated, and the model is updated. This is the same as the training of the other neural networks.
* `nn.CrossEntropyLoss` takes the scores of the shape [number of data, number of classes], so the output and the target are reshaped with `view`: [64, 64, 67] → [4096, 67], and [64, 64] → [4096]. (`-1` in `view` means "calculate this size automatically".)
* `model.train()` and `model.eval()` switch the model between the training mode and the evaluation mode (see [PyTorch](./pytorch.md)).
* Every 500 steps, the function `evaluate` calculates the average loss for the training data and for the test data.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: "# ----- 4. Training -----"
:end-before: "# ----- 5. Generation -----"
```

* After the training, the text is generated with the same function as step 2.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: 'print("-" * 50)'
```

* Execute the script. It takes about 10 seconds.
  ```
  %run textgen03.py
  ```
* The following is printed (the generated text is different in every environment).

```{code-block} text
:class: wrap

Using device: cpu
Step 1/3000: train loss = 4.715, test loss = 4.714
Step 500/3000: train loss = 2.353, test loss = 2.360
Step 1000/3000: train loss = 2.292, test loss = 2.303
Step 1500/3000: train loss = 2.292, test loss = 2.294
Step 2000/3000: train loss = 2.289, test loss = 2.281
Step 2500/3000: train loss = 2.275, test loss = 2.285
Step 3000/3000: train loss = 2.278, test loss = 2.288
--------------------------------------------------



Sachen lendedsap bererenan tther he ast Tunda lk toknd lo hera ur itind saimomar. sends a Andetavend ende Luner d anorinesor. d r. ir p mplllirewe, bNoute he, s tedis. yes th they haly loorig t sinoong br anothery tidane hed?" ane fr " ugene oga ow bikis l l.
Oned, is anke walshey Thale. f giry to
```

* At the first step the loss is about 4.7. If the model gave the same probability 1/67 to all the characters, the loss would be $-\ln(1/67) = \ln 67 = 4.20$. The untrained model gives random scores, so the loss is a little larger than that: it knows nothing yet.
* The loss decreases to about 2.3, and does not become lower than that, because the model looks at one character only.
* The generated text still has no words, but it is clearly different from that of step 2: the frequent pairs of characters such as "th" and "he" appear, and the lengths of the "words" and the lines are similar to those of the original text.
* Now we have a complete program: data → model → training → generation. In the following steps, we improve the model only.

## Step 4: Self-attention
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
* The hyperparameters are as follows. `embed_dim` is the size of the vector of each character. The learning rate is made smaller than that of step 3, because the model becomes larger.

```{literalinclude} ../transformer/textgen04.py
:language: python
:start-at: "# ----- 1. Hyperparameters -----"
:end-before: "device = "
```

* `import math` is added at the top (for `math.sqrt`).
* The `3. Model` part is replaced with the following. The `SelfAttention` class is the same calculation as the example above.
  - The mask is made for `block_size` characters, and its first T x T part (`self.mask[:T, :T]`) is used, because the text can be shorter than `block_size` (e.g. at the start of the generation).
* In `AttentionModel`, each character is converted to a vector of size `embed_dim` (not to the scores as in the bigram model), and the vector of its position is added. After the self-attention, the last linear layer (`head`) converts the vectors to the scores of the next character.

```{literalinclude} ../transformer/textgen04.py
:language: python
:start-at: "# ----- 3. Model -----"
:end-before: "# ----- 4. Training -----"
```

* The other parts are the same as step 3. Execute the script. It takes about 40 seconds with CPU.
  ```
  %run textgen04.py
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

Once. I was lifle wes permy gont torowther, Asid thep lakn't the so ay sin, hand ase red torun! Thery lowwa it thenda fur Ms awas itth therey.

Onecu tool. The abew atins w Oned,t as nokle. He cap all reat thof me and the the biak he to the srat wasiman ther. He hecatruge her tle bugre toertery ws o
```

* The loss becomes lower than that of step 3 (test loss: 2.29 → 2.02), because each character can now look at the characters before it.
* The generated text is still far from English, but some short words such as "was", "the", "and", and "her" start to appear.
* However, the attention is used only once, and its result is directly converted to the scores by one linear layer. This is too simple to use the collected information well.

## Step 5: Transformer
* Finally, we extend the model of step 4 to the Transformer, by adding the following.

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

* **Dropout** is also used after the self-attention and the MLP (see [Neural networks](./neural_network.md)).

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

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "num_heads = 4"
:end-at: "dropout = 0.1"
```

* The `SelfAttention` class becomes the multi-head attention. The vectors of the query, key, and value are split into `num_heads` parts, the attention is calculated for each of them, and the results are put together and passed to a linear layer (`proj`).

```{literalinclude} ../transformer/textgen05.py
:language: python
:pyobject: SelfAttention
```

* With B = 64 (batch size), T = 64 (text length), C = `embed_dim` = 128, and H = `num_heads` = 4, the shapes change as follows. After `transpose`, the heads are treated like a batch, so the attention is calculated for each head separately.

```
q = self.query(x)    [64, 64, 128]     [B, T, C]
  ↓ view             [64, 64, 4, 32]   split into 4 heads of 32
  ↓ transpose(1, 2)  [64, 4, 64, 32]   [B, H, T, C/H]
weight               [64, 4, 64, 64]   weights of each head
out = weight @ v     [64, 4, 64, 32]
  ↓ transpose(1, 2)  [64, 64, 4, 32]
  ↓ reshape          [64, 64, 128]     the heads are put together
```

* The `Block` class is the Transformer block in the above figure.

```{literalinclude} ../transformer/textgen05.py
:language: python
:pyobject: Block
```

* The `Transformer` class is the whole model. Compared with `AttentionModel` of step 4, the self-attention is replaced with `num_layers` blocks, and the layer normalization is added before the last linear layer.
  - `nn.Sequential(*blocks)` connects the blocks in the list in order. (`*` passes the items of the list one by one.)

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "class Transformer(nn.Module):"
:end-before: "# ----- 4. Training -----"
```

* The other parts are the same as step 4 (500 characters are generated instead of 300). Execute the script. It takes about 5 minutes with CPU, and is much faster with GPU.
  ```
  %run textgen05.py
  ```
* The following is printed.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 620483
Step 1/3000: train loss = 3.919, test loss = 3.921
Step 500/3000: train loss = 1.445, test loss = 1.478
Step 1000/3000: train loss = 1.234, test loss = 1.273
Step 1500/3000: train loss = 1.125, test loss = 1.166
Step 2000/3000: train loss = 1.071, test loss = 1.153
Step 2500/3000: train loss = 1.044, test loss = 1.114
Step 3000/3000: train loss = 1.002, test loss = 1.088
--------------------------------------------------


Once upon a time there was a little girl named Amy and of a frog with a class. One day, a long boy named Tim. The made little fish their room. They wanted to help his friends, he said, "What is his icy talked good." The girl laughed. Tim called his restor and said, "Peplie you fol the cake. I was a silver!"
Mom says and stuck Ben pat into the behind fly did not legd to cat and leaves, of fun. Lily was clapped to the far. Grandma poke the green went out away: I smart and dog!" They says. The old
```

* The loss becomes much lower. The text starts with "Once upon a time" like the stories, names such as Amy, Tim, Ben, and Lily appear, and most of the words are correct English words. However, the sentences often have no meaning, and some words are wrong (e.g. "restor" and "legd").
* The results of the three models are summarized as follows. Only the `3. Model` part of the program is different among them.

| Step | Model | Number of parameters | Test loss |
|------|-------|----------------------|-----------|
| 3 | Bigram model | 4,489 | 2.29 |
| 4 | Self-attention (once) | 74,947 | 2.02 |
| 5 | Transformer | 620,483 | 1.09 |

* The results in this page were obtained with CPU. The generated text depends on the environment (CPU or GPU, version of PyTorch), so yours will be different.
* Note that the model has only about 0.6 million parameters and learned from the text of 1 MB. The large language models have more than billions of parameters and learn from far larger text, but the basic mechanism is the same.

## Step 6: Chatbot
* The model of step 5 is not a chatbot. It only continues the given text: even if we give a question, it continues the text as a story.
* However, a chatbot is also a language model. The conversation so far is written as one text, and the model writes the continuation of the text, which is used as the answer of the bot.

```
USER: hi                               ┐
BOT: Hello! How can I help you?        │ the text so far
USER: what is the capital of France?   │ (given to the model)
BOT:                                   ┘
     The capital of France is Paris.   <- continued by the model
```

* Therefore we can make a chatbot only by changing the text for the training to conversations. **The model is the same as step 5.**
* ChatGPT etc. also work in this way, although the models and the training data are far larger.

### Conversation data
* `data/chat.txt` has about 4,000 short conversations (about 1 million characters). It was made by the script `data/make_chat.py`.

```
USER: i'm Fred
BOT: Nice to meet you, Fred!
USER: What's the capital of Canada?
BOT: The capital of Canada is Ottawa.
USER: how's it going?
BOT: I am fine, thank you. How about you?
USER: i am happy
BOT: Glad to hear that!
USER: thank you
BOT: You are welcome!
```

* The conversations are made by combining the following topics randomly.

| Topic | Example of the user | Answer of the bot |
|-------|---------------------|-------------------|
| Greeting | `hi`, `good morning` | `Hello! How can I help you?` |
| Your name | `my name is Ken` | `Nice to meet you, Ken!` |
| Asking your name | `what is my name?` | `Your name is Ken.` (the name told before) |
| Name of the bot | `who are you?` | `I am a tiny chatbot made with a Transformer.` |
| How are you | `how are you?` → `i am tired` | `I am fine, ...` → `You should get some rest.` |
| Capitals (16 countries) | `what is the capital of Japan?` | `The capital of Japan is Tokyo.` |
| Colors, animal sounds, food | `what color is the sky?` | `The sky is blue.` |
| Others | `can you sing?` | `Sorry, I don't know.` |
| Thanks, goodbye | `thank you`, `bye` | `You are welcome!` |

* The user lines are written in different ways (with or without a capital letter or `?`), as people do.
* Half of the names are random letters such as `Tvcadug`. The bot cannot memorize such names, so it has to learn to **copy the name** from the earlier line. This is a typical job of the attention.

### Code
* Only three parts are changed from step 5. First, two hyperparameters are changed.
  - The text is longer (`block_size`), so that the model can look at the earlier lines of the conversation.
  - The learning rate is larger. With the learning rate of step 5, the bot learned to copy the names much more slowly.

```{literalinclude} ../transformer/textgen06.py
:language: python
:start-at: "block_size = 128"
:end-at: "learning_rate = 2e-3"
:emphasize-lines: 1,3
```

* The text for the training is `data/chat.txt`.

```{literalinclude} ../transformer/textgen06.py
:language: python
:start-at: "# ----- 2. Data -----"
:end-at: "text = f.read()"
```

* The `5. Generation` part is replaced with the chat.
  - `reply` is almost the same as `generate` of step 5, but it stops at the end of the line, because the answer of the bot is one line.
  - The character with the highest score is chosen (`torch.argmax`), instead of the random choice. With the random choice, the bot sometimes chose a wrong character. For example, to the question about France, it once said "The capital of Brazil is Brasilia."
  - `history` keeps the conversation in the same format as `data/chat.txt`. The input of the user and `BOT: ` are added to it, and the model continues it.
  - `input()` shows a box to type in, both in Google Colab and in the terminal.
  - `while True:` repeats until `break` (see [If, for, and while](./if_for.md)). The chat ends when an empty line is entered.
  - The characters not used in `data/chat.txt` (e.g. Japanese characters) are removed from the input, because the model does not know them.

```{literalinclude} ../transformer/textgen06.py
:language: python
:start-at: "# ----- 5. Chat -----"
```

* Execute the script. It takes about 11 minutes with CPU, and is much faster with GPU.
  ```
  %run textgen06.py
  ```
* After the training, type a message and press Enter. Enter an empty line to finish. The following is an example.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 626876
Step 1/3000: train loss = 3.620, test loss = 3.614
Step 500/3000: train loss = 0.272, test loss = 0.280
Step 1000/3000: train loss = 0.235, test loss = 0.225
Step 1500/3000: train loss = 0.189, test loss = 0.201
Step 2000/3000: train loss = 0.187, test loss = 0.197
Step 2500/3000: train loss = 0.183, test loss = 0.195
Step 3000/3000: train loss = 0.177, test loss = 0.193
--------------------------------------------------
Talk to the bot. Enter an empty line to finish.
USER: hi
BOT: Hello! How can I help you?
USER: my name is Ken
BOT: Nice to meet you, Ken!
USER: what is my name?
BOT: Your name is Ken.
USER: how are you?
BOT: I am fine, thank you. How about you?
USER: i am tired
BOT: You should get some rest.
USER: what is the capital of France?
BOT: The capital of France is Paris.
USER: what sound does a cat make?
BOT: A cat says meow.
USER: tell me a joke
BOT: Nice to meet you, Xjoke!
USER: thank you
BOT: You are welcome!
```

* The loss is very small (about 0.2) compared with step 5, because the answers of the bot are always the same for the same question. Most of the loss comes from the lines of the user, which cannot be predicted.
* The bot answers correctly to the kinds of questions in `data/chat.txt`, and remembers the name told before: when the bot writes `Your name is`, the attention looks back at the name in the earlier line.
* However, it cannot answer other questions. To `tell me a joke`, which is not in the data, it wrote a strange answer.
* The following is another conversation with the same bot, which shows two more limitations.

```
USER: hello
BOT: Hello! How can I help you?
USER: my name is Mika
BOT: Nice to meet you, Mike!
USER: what color is a banana?
BOT: A banana is yellow.
USER: do you like ramen?
BOT: Yes! I love ramen.
USER: what is the capital of Germany?
BOT: The capital of Germany is Berlin.
USER: what is my name?
BOT: Your name is Berlin.
```

* **New words**: `Mika` is not in `data/chat.txt`, and the bot wrote `Mike`, a name in the data. The bot learned to copy names to some extent (thanks to the random names), but not perfectly. Names such as `Ken` and `Yuki`, which are in the data, are almost always correct.
* **Length of the text**: the model looks at the last `block_size` = 128 characters only. When `what is my name?` was asked, the line with the name was already out of the 128 characters, so the bot could not find it. Large language models also have such a limit (called the *context length*), but it is much longer (tens of thousands of tokens or more).
* The results in this page were obtained with CPU. The bot always chooses the character with the highest score, so the same question gets the same answer, but the answers may be different in other environments.

## Comparison with GAN

| | GAN | Transformer (language model) |
|---|-----|------------------------------|
| **Generates** | Image (all the pixels at once) | Text (one token by one) |
| **Networks** | Two (Generator and Discriminator) | One |
| **Training** | Two networks compete | Predict the next token |
| **Loss** | BCE (+ L1) | Cross entropy |
| **Randomness** | Random noise as the input | Random choice of the next token |

## Summary

**Key points:**
- **Language model**: predicts the next token from the text so far; the text is generated by repeating it
- **Tokenization and embedding**: characters → integers → vectors
- **Self-attention**: each character collects the information from the earlier characters
- **Transformer**: stack of the blocks of the self-attention and the MLP
- The program was made in the order of data → minimal model → generation → training, and then only the model was improved
- **Chatbot**: the same language model trained with conversations; the conversation is written as one text, and the model continues it

### Things to try
* Change `prompt` in the last line of `textgen05.py` to some words (e.g. `prompt="One day, a little dog"`), and see how the text continues. Only the characters contained in the training text can be used.
* Change `steps`, `embed_dim`, `num_heads`, or `num_layers` in `textgen05.py`, and see how the loss and the generated text change.
* Change `block_size` to a small value (e.g. 4). The model can look at fewer characters, so the text becomes poor.
* Remove `+ self.position_embedding(position)` in `textgen04.py`. The loss becomes close to that of step 3, which shows that the order of the characters is important.
* Use other text you like instead of `data/stories.txt`. You can also change `num_characters` in `data/make_stories.py` to use more stories.
* Add your own topics to `data/make_chat.py`, make `data/chat.txt` again, and train the chatbot of step 6. In Google Colab, `data/chat.txt` is made again as follows (in the terminal, `python make_chat.py` in the `data` directory).
  ```
  %cd data
  !python make_chat.py
  %cd ..
  ```

## Appendix: a chatbot with a pretrained model
* The chatbot of step 6 can answer only the kinds of questions in `data/chat.txt`.
* Real chatbots use far larger models trained with far more text. Many of such models are published, and they can be used easily with the [transformers](https://huggingface.co/docs/transformers) library of Hugging Face.
* Here we use **Qwen2.5-0.5B-Instruct**, a small chat model with about 0.5 billion parameters (about 800 times the model of step 6). It was trained with a huge amount of text, and then with conversations.

| | Step 6 | Qwen2.5-0.5B-Instruct |
|---|---|---|
| Number of parameters | 0.6 million | 494 million |
| Token | One character | A part of a word (151,665 kinds) |
| Training text | 1 MB of simple conversations | Trillions of tokens, then conversations |
| Can answer | The topics in `data/chat.txt` only | Many topics, also in Japanese |

* The script is `transformer/chatbot_pretrained.py`. The model (about 1 GB) is downloaded automatically at the first run. In Google Colab, `transformers` is already installed. On your own computer, install it by `pip install transformers`.

```{literalinclude} ../transformer/chatbot_pretrained.py
:language: python
:start-at: "# ----- 1. Settings -----"
```

* `AutoModelForCausalLM` loads the model. A *causal language model* is a model that predicts the next token, like our model.
* `tokenizer(prompt, return_tensors="pt")` converts the text to the IDs of the tokens, as PyTorch tensors (`"pt"`). `**inputs` passes them to `model.generate`.
* `model.generate` predicts the next token again and again, like `reply` of step 6. It stops when the model outputs the token meaning "end of the answer".
* `skip_special_tokens=True` removes the special tokens such as `<|im_end|>` from the answer.
* `tokenizer.apply_chat_template` converts the conversation to one text, like `history` of step 6. For example, the first message `Hello!` becomes the following text (shown with `show_prompt = True`).
  - `<|im_start|>user` and `<|im_start|>assistant` play the same role as `USER:` and `BOT:` of step 6. The model continues the text after `<|im_start|>assistant`.
  - The first part (`system`) is an instruction to the bot, which is added automatically.

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Hello!<|im_end|>
<|im_start|>assistant
```

* Execute the script.
  ```
  %run chatbot_pretrained.py
  ```
* The following is an example (it took about 15 seconds in total with CPU). The model chooses the next token randomly to some extent, so your answers will be different.
* In Google Colab, a warning about `HF_TOKEN` may be shown at the first run. You can ignore it.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 494032768
Number of tokens: 151665
Tokens of 'Transformers are amazing!': ['Transform', 'ers', ' are', ' amazing', '!'] [8963, 388, 525, 7897, 0]
--------------------------------------------------
Talk to the bot. Enter an empty line to finish.
USER: Hello!
BOT: Hello! How can I assist you today?
USER: My name is Mika.
BOT: Mika! Nice to meet you. Is there anything specific you'd like to discuss or ask about? I'm here to help with any questions you might have.
USER: What is the capital of France?
BOT: The capital of France is Paris. It's a city that has been its seat of government and culture for over 200 years.
USER: What is my name?
BOT: Your name is Mika.
USER: Explain what a Transformer is in two sentences.
BOT: A Transformer is a type of neural network architecture designed to model sequential data, such as natural language text or audio signals. It consists of multiple layers of transformer blocks that each process the input sequence through several transformations before producing an output sequence. The primary advantage of Transformers is their ability to handle large amounts of sequential data efficiently and accurately.
USER: 日本語で話せますか？
BOT: はい、日本語で話すことができます。何をお手伝いできますか？
USER: ありがとう
BOT: どういたしまして！他に何かお手伝いできることはありますか？
```

* The tokens are parts of words: `Transformers` is divided into `Transform` and `ers`. The model has 151,665 kinds of tokens, while the model of step 6 has 60 kinds of characters.
* The bot answers various questions, remembers the name, and also speaks Japanese.
* However, the answers are not always right. For example, "for over 200 years" in the answer about Paris is wrong, and the explanation of the Transformer has three sentences, not two. Small models often make such mistakes.
