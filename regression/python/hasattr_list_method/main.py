def has_put(a: list) -> bool:
    return hasattr(a, "put")


def has_append(a: list) -> bool:
    return hasattr(a, "append")


b = [1, 2]
assert hasattr(b, "append") and hasattr(b, "count")
assert not hasattr(b, "put")
assert has_append(b)
assert not has_put(b)
