def join_words(name: str, arguments: str) -> str:
    text = name
    for word in arguments.split(", "):
        text = text + word
    return text


assert join_words("f", "a, bb, c") == "fabbc"
