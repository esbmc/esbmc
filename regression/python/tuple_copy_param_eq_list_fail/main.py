def same(a: list, b: list) -> bool:
    return a == b


xs = [1, 2]
assert same(tuple(xs), [1, 2])
