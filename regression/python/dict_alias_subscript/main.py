def pick(p: int, q: int) -> int:
    d = {"a": p, "b": q}
    o = d
    return o["b"]


assert pick(1, 2) == 2
