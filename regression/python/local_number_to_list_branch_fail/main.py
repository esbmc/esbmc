def size(c: bool) -> int:
    x = 5
    if c:
        x = [1, 2]
        return len(x)
    return x * 2


assert size(False) == 11
