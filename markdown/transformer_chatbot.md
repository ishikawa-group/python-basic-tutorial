# Transformer (chatbot)
* In the [previous page](./transformer.md), we made a Transformer that generates text. In this page, we make it a **chatbot**.
* In the last part, we also use a much larger chatbot model that is already trained.
* The scripts are in the same `transformer` directory as the previous page, and they are executed in the same way (see [Preparation](./transformer.md#preparation)). The GPU runtime is recommended.

## From text generation to a chatbot
* The model of the previous page is not a chatbot. It only continues the given text: even if we give a question, it continues the text as a story.
* However, a chatbot is also a language model. The conversation so far is written as one text, and the model writes the continuation of the text, which is used as the answer of the bot.

```
USER: hi                               ┐
BOT: Hello! How can I help you?        │ the text so far
USER: what is the capital of France?   │ (given to the model)
BOT:                                   ┘
     The capital of France is Paris.   <- continued by the model
```

* Therefore we can make a chatbot only by changing the text for the training to conversations. **The model is the same as the previous page.**
* ChatGPT etc. also work in this way, although the models and the training data are far larger.

## Conversation data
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
| Greeting, thanks, goodbye | `hi`, `thank you` | `Hello! How can I help you?`, `You are welcome!` |
| Your name | `my name is Ken` → `what is my name?` | `Nice to meet you, Ken!` → `Your name is Ken.` |
| Name of the bot | `who are you?` | `I am a tiny chatbot made with a Transformer.` |
| How are you | `how are you?` → `i am tired` | `I am fine, ...` → `You should get some rest.` |
| Capitals (16 countries) | `what is the capital of Japan?` | `The capital of Japan is Tokyo.` |
| Colors, animal sounds, food | `what color is the sky?` | `The sky is blue.` |
| Others | `can you sing?` | `Sorry, I don't know.` |

* The user lines are written in different ways (with or without a capital letter or `?`), as people do.
* Half of the names are random letters such as `Tvcadug`. The bot cannot memorize such names, so it has to learn to **copy the name** from the earlier line. This is a typical job of the attention.

## Code
* The script is `textgen05.py`. It is the same as `textgen04.py` of the previous page except the following four parts.
* First, two hyperparameters are changed.
  - The text is longer (`block_size`), so that the model can look at the earlier lines of the conversation.
  - The learning rate is larger. With the learning rate of `textgen04.py`, the bot learned to copy the names much more slowly.

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "block_size = 128"
:end-at: "learning_rate = 2e-3"
:emphasize-lines: 1,3
```

* Second, the text for the training is `data/chat.txt`.

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "# ----- 2. Data -----"
:end-at: "text = f.read()"
```

* Third, in the `4. Generation` part, the function `generate` is replaced with `reply`, which makes the answer of the bot. The differences are:
  1. It takes the character with the highest score (`torch.argmax`) instead of a random choice, so the softmax is not needed. With the random choice, the bot sometimes chose a wrong character. (`keepdim=True` keeps the shape [1, 1], so `torch.cat` works as before.)
  2. It stops at the end of the line, because the answer of the bot is one line (100 characters at most).
  3. It returns only the new part of the text (the answer): the first `len(history)` characters are removed.

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "# ----- 4. Generation -----"
:end-before: "# ----- 5. Training -----"
```

* Fourth, the last lines (after the training) are replaced with the chat.
  - `history` keeps the conversation in the same format as `data/chat.txt`. The input of the user and `BOT: ` are added to it, and the model continues it.
  - `input()` shows a box to type in, both in Google Colab and in the terminal.
  - `while True:` repeats until `break` (see [If, for, and while](./if_for.md)). The chat ends when an empty line is entered.
  - The characters not used in `data/chat.txt` (e.g. Japanese characters) are removed from the input, because the model does not know them.

```{literalinclude} ../transformer/textgen05.py
:language: python
:start-at: "# Chat with the trained model"
```

## Result
* Execute the script. It takes about 13 minutes with CPU, and is much faster with GPU.
  ```
  %run textgen05.py
  ```
* After the training, type a message and press Enter. Enter an empty line to finish. The following is an example.

```{code-block} text
:class: wrap

Using device: cpu
Number of parameters: 626876
Step 1/3000: train loss = 3.626, test loss = 3.621
Step 500/3000: train loss = 0.272, test loss = 0.280
Step 1000/3000: train loss = 0.234, test loss = 0.225
Step 1500/3000: train loss = 0.192, test loss = 0.205
Step 2000/3000: train loss = 0.187, test loss = 0.196
Step 2500/3000: train loss = 0.183, test loss = 0.196
Step 3000/3000: train loss = 0.176, test loss = 0.194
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
BOT: Nice to meet you, Rjoke!
USER: thank you
BOT: You are welcome!
```

* The loss is very small (about 0.2) compared with the previous page, because the answers of the bot are always the same for the same question. Most of the loss comes from the lines of the user, which cannot be predicted.
* The bot answers correctly to the kinds of questions in `data/chat.txt`, and remembers the name told before: when the bot writes `Your name is`, the attention looks back at the name in the earlier line.
* However, the bot has clear limitations.
  - **Unknown questions**: to `tell me a joke`, which is not in the data, it wrote a strange answer.
  - **New words**: a name that is not in `data/chat.txt` is sometimes copied wrongly. For example, the bot wrote `Daike` for `Daisuke`. It learned to copy names to some extent (thanks to the random names), but not perfectly.
  - **Length of the text**: the model looks at the last `block_size` = 128 characters only. When the name was told more than 128 characters before, the bot cannot find it: in one conversation, it answered `Your name is Berlin.` just after talking about Germany. Large language models also have such a limit (called the *context length*), but it is much longer (tens of thousands of tokens or more).
* The bot always chooses the character with the highest score, so the same question always gets the same answer in your environment, but it may be different from this page.

## A chatbot with a pretrained model
* Our chatbot can answer only the kinds of questions in `data/chat.txt`.
* Real chatbots use far larger models trained with far more text. Many of such models are published, and they can be used easily with the [transformers](https://huggingface.co/docs/transformers) library of Hugging Face.
* Here we use **Qwen2.5-0.5B-Instruct**, a small chat model with about 0.5 billion parameters (about 800 times our chatbot). It was trained with a huge amount of text, and then with conversations.

| | Our chatbot | Qwen2.5-0.5B-Instruct |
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
* `model.generate` predicts the next token again and again, like `reply` of our chatbot. It stops when the model outputs the token meaning "end of the answer".
* `skip_special_tokens=True` removes the special tokens such as `<|im_end|>` from the answer.
* `tokenizer.apply_chat_template` converts the conversation to one text, like `history` of our chatbot. For example, the first message `Hello!` becomes the following text (shown with `show_prompt = True`).
  - `<|im_start|>user` and `<|im_start|>assistant` play the same role as `USER:` and `BOT:` of our chatbot. The model continues the text after `<|im_start|>assistant`.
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

* The tokens are parts of words: `Transformers` is divided into `Transform` and `ers`. The model has 151,665 kinds of tokens, while our chatbot has 60 kinds of characters.
* The bot answers various questions, remembers the name, and also speaks Japanese.
* However, the answers are not always right. For example, "for over 200 years" in the answer about Paris is wrong, and the explanation of the Transformer has three sentences, not two. Small models often make such mistakes.


## Summary

**Key points:**
- **Chatbot**: the same language model trained with conversations; the conversation is written as one text, and the model continues it
- The model of the chatbot is the same as that of the text generation; only the data and the way to use the generated text are different
- A language model can answer only what it learned: our chatbot knows the topics in `data/chat.txt` only, while the large models learned from a huge amount of text

### Things to try
* Add your own topics to `data/make_chat.py`, make `data/chat.txt` again, and train the chatbot. In Google Colab, `data/chat.txt` is made again by the following line (`cd data && python make_chat.py` moves to `data` and then runs the script; the directory of the notebook is not changed). On your own computer, run the same command (without `!`) in the terminal, and then go back to the `transformer` directory by `cd ..`.
  ```
  !cd data && python make_chat.py
  ```
* Change `block_size` of `textgen05.py` to a small value (e.g. 32), and see whether the bot still remembers your name.
* Set `show_prompt = True` in `chatbot_pretrained.py`, and see the text given to the pretrained model.
