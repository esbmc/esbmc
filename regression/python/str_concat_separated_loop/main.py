width = 1
text = "f"
for word in ["a", "bb", "c"]:
    if width == 1:
        separator = ""
    else:
        separator = ", "
    width = width + len(word) + len(separator)
    text = text + separator + word
assert text == "fa, bb, c"
