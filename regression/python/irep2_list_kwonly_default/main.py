def has(*, xs=[1, 2]):
    return 2 in xs


def same(*, xs=[1, 2]):
    return xs == [1, 2]


assert has()
assert same()
