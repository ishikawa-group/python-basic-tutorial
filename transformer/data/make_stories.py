# Make stories.txt: about 1.1 million characters of short stories from the TinyStories dataset
#
# TinyStories: R. Eldan and Y. Li, "TinyStories: How Small Can Language Models Be and Still
# Speak Coherent English?" (2023). The stories are simple, written with the words that small children know.
# https://huggingface.co/datasets/roneneldan/TinyStories
# License: CDLA-Sharing-1.0 (https://cdla.dev/sharing-1-0/)
#
# Run in the "transformer/data" directory: python make_stories.py
import urllib.request

url = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt"
num_characters = 1_100_000


def is_simple(story):
    """True if the story has only the usual characters (letters, digits, and marks)."""
    return all([c == "\n" or 32 <= ord(c) < 127 for c in story])


print("Downloading", url)
with urllib.request.urlopen(url) as f:
    raw = f.read().decode("utf-8")

# The stories are separated by <|endoftext|>. The first part is skipped, because it is the end of a story.
stories = []
total = 0
for story in raw.split("<|endoftext|>")[1:]:
    story = story.strip()
    if story == "" or not is_simple(story):
        continue
    lines = [line.strip() for line in story.split("\n") if line.strip() != ""]
    story = "\n".join(lines)
    stories.append(story)
    total += len(story) + 2
    if total > num_characters:
        break

text = "\n\n".join(stories) + "\n"   # one empty line between the stories
with open("stories.txt", "w", encoding="utf-8") as f:
    f.write(text)
print(f"Number of stories: {len(stories)}")
print(f"Number of characters: {len(text)}")
