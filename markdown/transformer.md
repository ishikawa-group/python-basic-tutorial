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

## Building the program step by step
* In this page, we make the program of the text generation **little by little**, in five steps.
* The script of each step can be executed by itself, so you can see what each part does before going to the next step.

| Step | Script | What is added | What you see |
|------|--------|---------------|--------------|
| 1 | `textgen01.py` | Data | Text converted to integers, pairs of input and target |
| 2 | `textgen02.py` | Minimal model and generation | Text generated before the training (random characters) |
| 3 | `textgen03.py` | Training | Text generated after the training |
| 4 | `textgen04.py` | Self-attention (in the model) | Lower loss |
| 5 | `textgen05.py` | Transformer blocks (in the model) | Text that looks like English |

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

### Preparation
* The text in `transformer/data/shakespeare.txt` is used for the training. It contains about 1.1 million characters from the plays of Shakespeare ([source](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)).
* To run the scripts in Google Colab, download the repository and move to the `transformer` directory. Do the following in a code cell.
  ```
  !git clone https://github.com/ishikawa-group/python-basic-tutorial.git
  %cd python-basic-tutorial/transformer
  ```
* When you have already downloaded the repository, move to the directory by `%cd /content/python-basic-tutorial/transformer`.
* The training in steps 4 and 5 is much faster with GPU, so choose the GPU runtime beforehand (see [Environment setup](./setup.md)).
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

* The tokenization is done in this step. The embedding is a part of the model, so it appears from step 2.

### Code
* Two hyperparameters are needed for the data. One batch has `batch_size` texts, each of which has `block_size` characters.
* `torch.manual_seed(0)` fixes the random numbers, so that the same result is obtained when the script is executed again.
* `device` is GPU when it is available.

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "torch.manual_seed(0)"
:end-before: "# ----- 2. Data -----"
```

* The text file is read as one string. The `Tokenizer` class has the table of all the characters used in the text, and converts a string to a list of integers (`encode`) and back (`decode`).

```{literalinclude} ../transformer/textgen01.py
:language: python
:start-at: "# ----- 2. Data -----"
:end-before: "tokenizer = Tokenizer(text)"
```

* The whole text is converted to integers, and divided into the training data (the first 90%) and the test data (the last 10%). The test data is not used for the training, but for checking the model with the text it has not seen.
* `get_batch` picks up random parts of the text. The target `y` is the input `x` shifted by one character.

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

```
Using device: cpu
Number of characters: 1115394
First 100 characters:
First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You
--------------------------------------------------
Number of kinds of the characters (vocab_size): 65
Characters: ['\n', ' ', '!', '$', '&', "'", ',', '-', '.', '3', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
encode('Hello') -> [20, 43, 50, 50, 53]
decode([20, 43, 50, 50, 53]) -> Hello
--------------------------------------------------
Shape of x: torch.Size([64, 64]), shape of y: torch.Size([64, 64])
x[0] (first 8): [50, 49, 47, 52, 45, 1, 61, 47] = 'lking wi'
y[0] (first 8): [49, 47, 52, 45, 1, 61, 47, 58] = 'king wit'
when the input is 'l', the next character is 'k'
when the input is 'lk', the next character is 'i'
when the input is 'lki', the next character is 'n'
when the input is 'lkin', the next character is 'g'
when the input is 'lking', the next character is ' '
when the input is 'lking ', the next character is 'w'
when the input is 'lking w', the next character is 'i'
when the input is 'lking wi', the next character is 't'
```

* The text has 65 kinds of characters, so each character becomes an integer from 0 to 64.
* One batch has 64 texts of 64 characters.
* There is a target at every position of the input, so the model learns to predict the next character from the first 1, 2, ..., 64 characters at the same time.

## Step 2: Minimal model and generation
* Next, we add a model and the function to generate text. The model is not trained yet in this step.

### Bigram model
* We start from the simplest model: it predicts the next character **from the current character only**. This is called the **bigram model** (a bigram is a pair of neighboring characters).
* The model is just a table of 65 x 65 numbers. The row of the current character gives the scores of the 65 characters for the next character. These scores are called **logits**.
* `nn.Embedding(vocab_size, vocab_size)` is used as the table: each character (ID) is converted to a vector of 65 numbers, and the vector is used as the scores as it is.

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
* Because the character is chosen randomly according to the probabilities, different text is generated every time.

```{literalinclude} ../transformer/textgen02.py
:language: python
:start-at: "# ----- 5. Generation -----"
:end-before: "# ----- Check"
```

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

```
Using device: cpu
Shape of the input: torch.Size([64, 64])
Shape of the output: torch.Size([64, 64, 65])
--------------------------------------------------

UvAGjH
uGsLWR!'RXHwottn?oEFisxmyn!OLT'vjItspA DLhFaL:Q!aE?FY$ukQPCSoVFYb;GD,$!MtH.Y.NKdUAUhreZKy!DLiQ!VfAZ
BdvA,$YE&FY$R?,x?v!?tnGNVtCYaM3D,dzQNPDLrkx?M;OvjdnmDuJdUEsTCWeShF
xNdfBb &ywo$uzgaLF3fBHOrCJdP vJeheZsHYJdTmLsMxCeZZlIr!YfproAz,$pygsYJe
g
uIUQKUQzGPm$pxCtUO,F.Kk
R!X
pyBb?Ux?oE-yBVS3 KVAk
uwh
```

* The model gives 65 scores at each of the 64 positions of the 64 texts.
* The model is **not trained yet**, so the generated text is just a row of random characters.

## Step 3: Training
* Then we train the model. With this step, the program has all the five parts.

### Loss function
* Predicting the next character is the classification problem: choose one from all the characters (65 kinds in the example below).
* The **cross entropy loss** is used for it, which is the extension of the binary cross entropy loss to many classes. In PyTorch, `nn.CrossEntropyLoss` is used.
* The softmax function is included in `nn.CrossEntropyLoss`, so the model outputs the scores before the softmax (logits).

### Code
* Two hyperparameters for the training are added.

```{literalinclude} ../transformer/textgen03.py
:language: python
:start-at: "steps = 3000"
:end-at: "learning_rate = 1e-2"
```

* In each step of the training, one batch is given to the model, the loss between the output and the target is calculated, and the model is updated. This is the same as the training of the other neural networks.
* `nn.CrossEntropyLoss` takes the scores of the shape [number of data, number of classes], so the output and the target are reshaped with `view`.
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

```
Using device: cpu
Step 1/3000: train loss = 4.522, test loss = 4.545
Step 500/3000: train loss = 2.519, test loss = 2.549
Step 1000/3000: train loss = 2.468, test loss = 2.496
Step 1500/3000: train loss = 2.465, test loss = 2.494
Step 2000/3000: train loss = 2.460, test loss = 2.487
Step 2500/3000: train loss = 2.464, test loss = 2.493
Step 3000/3000: train loss = 2.447, test loss = 2.494
--------------------------------------------------

ATherewhe whebur terand the athensins, t schur GLustur nd, merer's He, nslasid, prutoue ns
Wimushathand iromelXELO, thm t CKI ly, th to s, ord 'd, gnnthe horn.

LULas
Ase t t.
IEELO:
Bulgsotenoweagofed shouirarethifey ronofe g:

ARINThane'Thourefoter, fot Congod arorewn's my bobyont
Br prtra hermy, 
```

* At the first step the loss is about 4.5. When all the 65 characters have the same probability, the loss is $\ln 65 = 4.17$, so the model knows nothing yet.
* The loss decreases to about 2.5, and does not become lower than that, because the model looks at one character only.
* The generated text still has no words, but it is clearly different from that of step 2: the frequent pairs of characters such as "th" and "he" appear, and the lengths of the "words" and the lines are similar to those of the original text.
* Now we have a complete program: data → model → training → generation. In the following steps, we improve the model only.

## Step 4: Self-attention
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

* The `3. Model` part is replaced with the following. The `SelfAttention` class is the same calculation as the example above.
* In `AttentionModel`, each character is converted to a vector of size `embed_dim` (not to the scores as in the bigram model), and the vector of its position is added. After the self-attention, the last linear layer (`head`) converts the vectors to the scores of the next character.

```{literalinclude} ../transformer/textgen04.py
:language: python
:start-at: "# ----- 3. Model -----"
:end-before: "# ----- 4. Training -----"
```

* The other parts are the same as step 3. Execute the script. It takes about 30 seconds with CPU.
  ```
  %run textgen04.py
  ```
* The following is printed.

```
Using device: cpu
Number of parameters: 74433
Step 1/3000: train loss = 4.094, test loss = 4.095
Step 500/3000: train loss = 2.415, test loss = 2.451
Step 1000/3000: train loss = 2.314, test loss = 2.349
Step 1500/3000: train loss = 2.294, test loss = 2.350
Step 2000/3000: train loss = 2.271, test loss = 2.330
Step 2500/3000: train loss = 2.272, test loss = 2.329
Step 3000/3000: train loss = 2.261, test loss = 2.323
--------------------------------------------------

Adn, Go thuriongo chalis, ay fr he, erthe fen, thiigr,
im adenen tho bru
CAins douns pisp owus hindis.

FYRCOLANU:
GHiss hof, Gyou don whe ry, ir fion utch meas tor nost!

Farpey thanw.

Her seat oty;
And ot sheard Of:
Don ndigot paly telfas,
That dosurs spnee,-
Hasme!

Sidim ll aicch,
Wino,--
biven
```

* The loss becomes lower than that of step 3 (test loss: 2.49 → 2.32), because each character can now look at the characters before it.
* The generated text is still far from English, but some short words and the format of the play (a name, a colon, and the lines) start to appear.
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

* The `Block` class is the Transformer block in the above figure.

```{literalinclude} ../transformer/textgen05.py
:language: python
:pyobject: Block
```

* The `Transformer` class is the whole model. Compared with `AttentionModel` of step 4, the self-attention is replaced with `num_layers` blocks, and the layer normalization is added before the last linear layer.

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "class Transformer(nn.Module):"
:end-before: "# ----- 4. Training -----"
```

* The other parts are the same as step 4 (500 characters are generated instead of 300). Execute the script. It takes about 4 minutes with CPU, and is much faster with GPU.
  ```
  %run textgen05.py
  ```
* The following is printed.

```
Using device: cpu
Number of parameters: 619969
Step 1/3000: train loss = 3.967, test loss = 3.979
Step 500/3000: train loss = 1.893, test loss = 1.983
Step 1000/3000: train loss = 1.632, test loss = 1.792
Step 1500/3000: train loss = 1.527, test loss = 1.712
Step 2000/3000: train loss = 1.494, test loss = 1.673
Step 2500/3000: train loss = 1.445, test loss = 1.641
Step 3000/3000: train loss = 1.416, test loss = 1.617
--------------------------------------------------

ROMEO:
O, sir?

NORTHUMBERLAND:
Sirrah, that did swear for an he dugs.

LEONTES:
I wold.

ESCALUS:
That hear my course luke's no country,
For mercy, in as hide fine rather while;
To herisherides in the tell capt?

HENRY BOLINGBROKE:
Alain Therence love and more; the world to be'er they sacrified,
And comity, which my beloved met to pain. How power be negland?

NORTHUMAEL:
The compass I must of somef mild in.

DUKE OF AUMERLE:
Must me so.

NORTER:
Straites him, will not I shall not: I have coreed
```

* The loss becomes much lower. The model has learned the format of the play (a name of the character, a colon, and the lines), and many of the words are correct English words, although the text has no meaning.
* The results of the three models are summarized as follows. Only the `3. Model` part of the program is different among them.

| Step | Model | Number of parameters | Test loss |
|------|-------|----------------------|-----------|
| 3 | Bigram model | 4,225 | 2.49 |
| 4 | Self-attention (once) | 74,433 | 2.32 |
| 5 | Transformer | 619,969 | 1.62 |

* The results in this page were obtained with CPU. The generated text depends on the environment (CPU or GPU, version of PyTorch), so yours will be different.
* Note that the model has only about 0.6 million parameters and learned from the text of 1 MB. The large language models have more than billions of parameters and learn from far larger text, but the basic mechanism is the same.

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

### Things to try
* Change `prompt` in the last line to some words (e.g. `prompt="ROMEO:"`), and see how the text continues. Only the characters contained in the training text can be used.
* Change `steps`, `embed_dim`, `num_heads`, or `num_layers` in `textgen05.py`, and see how the loss and the generated text change.
* Change `block_size` to a small value (e.g. 4). The model can look at fewer characters, so the text becomes poor.
* Remove `+ self.position_embedding(position)` in `textgen04.py`. The loss becomes close to that of step 3, which shows that the order of the characters is important.
* Replace `data/shakespeare.txt` with other text you like.
