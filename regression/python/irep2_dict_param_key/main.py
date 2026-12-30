def remaining(key: str) -> int:
    counts = {"a": 1, "b": 2}
    del counts[key]
    return counts.pop("b")


def popped(key: str) -> int:
    counts = {"a": 1, "b": 2}
    return counts.pop(key)


assert remaining("a") == 2
assert popped("a") == 1
