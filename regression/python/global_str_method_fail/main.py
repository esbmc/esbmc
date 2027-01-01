word = "abc"


def upper() -> None:
    global word
    word = word.upper()


upper()
assert word == "abc"
