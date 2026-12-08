def total(d: dict[str, int]) -> int:
    t: int = 0
    for v in d.values():
        t = t + v
    for k, v in d.items():
        t = t + v
    for k in d:
        t = t + 1
    return t


assert total({"a": 1, "b": 2}) == 8
