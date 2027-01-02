def size(c: bool, s: str):
    if c:
        return len(s)
    return "a"


x = size(True, "abc")
assert isinstance(x, int)
