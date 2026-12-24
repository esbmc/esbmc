def blank(b: bytes) -> bool:
    return b.isspace()


assert blank(b"\x1c")
