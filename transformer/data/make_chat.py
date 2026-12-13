# Make simple conversations for the chatbot (textgen06.py) and save them to chat.txt
#
#   USER: hi
#   BOT: Hello! How can I help you?
#   USER: my name is Ken
#   BOT: Nice to meet you, Ken!
#   ...
#
# Run in the "transformer/data" directory: python make_chat.py
import random

random.seed(0)

# Names: the bot has to copy the name from the question, so many different names are used.
# The names in test_names are not used in chat.txt, to check if the chatbot can use new names.
names = ["Ken", "Yuki", "Hana", "Taro", "Emma", "Liam", "Olivia", "Noah", "Ava", "Lucas",
         "Mia", "Leo", "Sora", "Riku", "Aoi", "Mei", "Kenta", "Haruto", "Yui", "Sakura",
         "Anna", "Ben", "Chris", "David", "Ella", "Frank", "Grace", "Henry", "Iris", "Jack",
         "Kate", "Lily", "Mark", "Nina", "Oscar", "Paul", "Rosa", "Sam", "Tom", "Una",
         "Victor", "Wendy", "Xavier", "Yoko", "Zoe", "Akira", "Daiki", "Emi", "Fumi", "Goro",
         "Hiro", "Ichiro", "Jun", "Kaito", "Mami", "Naoki", "Ryo", "Shun", "Takumi", "Yuto",
         "Alice", "Bob", "Carol", "Dan", "Eve", "Fred", "Gina", "Hugo", "Ivy", "Jane",
         "Kevin", "Laura", "Mike", "Nora", "Owen", "Peter", "Ruby", "Sara", "Tina", "Vera"]
test_names = ["Mika", "Daisuke", "Sophie", "Ethan", "Chika", "Ryota", "Julia", "Mio"]


def random_name():
    """Half of the names are random letters (e.g. Qelotu). The bot cannot memorize them, so it has to copy them."""
    if random.random() < 0.5:
        return random.choice(names)
    while True:
        name = "".join([random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(random.randint(3, 7))])
        name = first_upper(name)
        if name not in test_names:
            return name


capitals = {"Japan": "Tokyo", "France": "Paris", "Italy": "Rome", "Germany": "Berlin",
            "China": "Beijing", "Korea": "Seoul", "Spain": "Madrid", "the UK": "London",
            "the USA": "Washington, D.C.", "Canada": "Ottawa", "Egypt": "Cairo",
            "Australia": "Canberra", "India": "New Delhi", "Russia": "Moscow",
            "Thailand": "Bangkok", "Brazil": "Brasilia"}
colors = {"the sky": "blue", "grass": "green", "a banana": "yellow", "snow": "white",
          "a tomato": "red", "an orange": "orange", "coal": "black", "a lemon": "yellow",
          "the sea": "blue", "milk": "white", "chocolate": "brown", "a strawberry": "red"}
sounds = {"a dog": "woof", "a cat": "meow", "a cow": "moo", "a duck": "quack",
          "a sheep": "baa", "an owl": "hoot", "a pig": "oink", "a frog": "ribbit"}
foods = ["pizza", "sushi", "ramen", "curry", "apples", "ice cream", "chocolate", "bread",
         "rice", "coffee", "tea", "cake"]
moods = {"i am good": "Glad to hear that!", "i'm fine": "Glad to hear that!",
         "great": "Glad to hear that!", "i am happy": "Glad to hear that!",
         "i am tired": "You should get some rest.", "i'm sleepy": "You should get some rest.",
         "i am sad": "I am sorry to hear that.", "not good": "I am sorry to hear that.",
         "i am hungry": "Let's eat something!"}


def first_upper(s):
    return s[0].upper() + s[1:]


def user_text(s):
    """People write in different ways: sometimes with a capital letter, sometimes without '?'."""
    if random.random() < 0.3:
        s = first_upper(s)
    if s.endswith("?") and random.random() < 0.3:
        s = s[:-1]
    return s


def greeting(state):
    word = random.choice(["hi", "hello", "hey", "hi there", "good morning", "good evening"])
    if word.startswith("good"):
        return [(word, first_upper(word) + "! How can I help you?")]
    return [(word, "Hello! How can I help you?")]


def my_name(state):
    name = random_name()
    state["name"] = name
    text = random.choice(["my name is {}", "i am {}", "call me {}", "i'm {}"]).format(name)
    return [(text, f"Nice to meet you, {name}!")]


def ask_my_name(state):
    text = random.choice(["what is my name?", "do you know my name?", "who am i?"])
    if "name" in state:
        return [(text, f"Your name is {state['name']}.")]
    return [(text, "I don't know your name. What is your name?")]


def your_name(state):
    text = random.choice(["what is your name?", "who are you?", "what are you?"])
    return [(text, "I am a tiny chatbot made with a Transformer.")]


def how_are_you(state):
    text = random.choice(["how are you?", "how are you doing?", "how's it going?"])
    mood = random.choice(list(moods))
    return [(text, "I am fine, thank you. How about you?"), (mood, moods[mood])]


def capital(state):
    country = random.choice(list(capitals))
    text = random.choice(["what is the capital of {}?", "what's the capital of {}?",
                          "tell me the capital of {}"]).format(country)
    return [(text, f"The capital of {country} is {capitals[country]}.")]


def color(state):
    thing = random.choice(list(colors))
    text = random.choice(["what color is {}?", "what is the color of {}?"]).format(thing)
    return [(text, f"{first_upper(thing)} is {colors[thing]}.")]


def sound(state):
    animal = random.choice(list(sounds))
    text = random.choice(["what does {} say?", "what sound does {} make?"]).format(animal)
    return [(text, f"{first_upper(animal)} says {sounds[animal]}.")]


def like(state):
    food = random.choice(foods)
    return [(f"do you like {food}?", f"Yes! I love {food}.")]


def unknown(state):
    text = random.choice(["what time is it?", "what is the weather today?", "can you sing?",
                          "can you dance?", "where do you live?"])
    return [(text, "Sorry, I don't know.")]


def ending(state):
    if random.random() < 0.5:
        return [(random.choice(["thank you", "thanks", "thank you!"]), "You are welcome!")]
    return [(random.choice(["bye", "goodbye", "see you"]), "Goodbye! Have a nice day.")]


# my_name and ask_my_name appear twice, because copying the names is the most difficult for the bot
topics = [my_name, my_name, ask_my_name, ask_my_name, your_name, how_are_you, capital, color, sound, like, unknown]


def conversation():
    state = {}
    turns = []
    if random.random() < 0.7:
        turns += greeting(state)
    for _ in range(random.randint(2, 4)):
        topic = random.choice(topics)
        if topic is ask_my_name and "name" not in state and random.random() < 0.7:
            turns += my_name(state)   # usually the name is told before it is asked
        turns += topic(state)
    if random.random() < 0.6:
        turns += ending(state)
    lines = []
    for user, bot in turns:
        lines.append("USER: " + user_text(user))
        lines.append("BOT: " + bot)
    return "\n".join(lines)


if __name__ == "__main__":
    text = "\n\n".join([conversation() for _ in range(4000)]) + "\n"
    with open("chat.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Number of characters: {len(text)}")
    print(text[:600])
