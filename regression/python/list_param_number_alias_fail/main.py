def has(xs: list) -> bool:
    return 1 in xs


a = [2]
b = a
b.append(1.0)
assert not has(a)
