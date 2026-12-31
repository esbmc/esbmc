def first(d: dict[str, int] = None) -> int:
    return d["a"]


assert first({"a": 1}) == 1
first()
