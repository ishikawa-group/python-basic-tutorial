# Chatbot with a pretrained model (Qwen2.5-0.5B-Instruct) from Hugging Face
# The model is downloaded automatically at the first run (about 1 GB).
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)

# ----- 1. Settings -----
model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # A small chat model with about 0.5 billion parameters
max_new_tokens = 200   # Maximum number of tokens in one answer
show_prompt = False    # True: show the text given to the model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----- 2. Model -----
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
print(f"Number of parameters: {sum([p.numel() for p in model.parameters()])}")
print(f"Number of tokens: {len(tokenizer)}")

# A token is a part of a word, not a character
ids = tokenizer.encode("Transformers are amazing!")
print("Tokens of 'Transformers are amazing!':", [tokenizer.decode([i]) for i in ids], ids)

# ----- 3. Chat -----
print("-" * 50)
print("Talk to the bot. Enter an empty line to finish.")
messages = []   # the conversation so far
while True:
    user = input("USER: ")
    if user == "":
        break
    messages.append({"role": "user", "content": user})

    # The conversation is converted to one text, like data/chat.txt of textgen06.py
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if show_prompt:
        print(prompt)

    # The model predicts the next token again and again, like reply() of textgen06.py
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    new_tokens = output[0, inputs["input_ids"].shape[1]:]   # only the generated part
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print("BOT: " + answer)
    messages.append({"role": "assistant", "content": answer})
