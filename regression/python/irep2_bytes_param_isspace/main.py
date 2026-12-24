def blank(b: bytes) -> bool:
    return b.isspace()


assert blank(b" \t")
# U+001C is white space in a str but not in a bytes.
assert not blank(b"\x1c")
