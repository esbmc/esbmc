def has(d: dict) -> bool:
    return 1.0 in d


def read(d: dict) -> int:
    return d[1.0] + d.get(True, 0)


def put(d: dict) -> int:
    d[1.0] = 7
    return len(d)


def drop(d: dict) -> int:
    del d[True]
    return len(d)


def take(d: dict) -> int:
    return d.pop(1.0)


assert has({1: 5})
assert not has({2: 5})
assert read({1: 5}) == 10
assert put({1: 5}) == 1
assert drop({1: 5, 2: 6}) == 1
assert take({1: 5}) == 5
