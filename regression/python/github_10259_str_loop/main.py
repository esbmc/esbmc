def total(s: str) -> int:
    r: int = 0
    for c in s:
        r += len(c)
    return r


assert total("ab") == 2
