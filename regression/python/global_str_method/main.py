word = "abc"
line = "  ab "


def upper() -> None:
    global word
    word = word.upper()


def trim() -> None:
    global line
    line = line.strip()


upper()
assert word == "ABC"
trim()
assert line == "ab"
