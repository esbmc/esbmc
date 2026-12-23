def add(xs: list) -> None:
    xs.append(1.0)


def has(xs: list) -> bool:
    return 1 in xs


a = [2]
add(a)
assert not has(a)
