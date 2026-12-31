def count(d: dict[str, int] = None) -> int:
    if d is None:
        d = {}
    d["new"] = 1
    return len(d)


assert count() != 1 or count({"a": 1}) != 2
