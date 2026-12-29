def count(s: str) -> int:
    r: int = 0
    for c in s:
        if c == "b":
            r += 1
    return r


assert count("abcb") == 2
