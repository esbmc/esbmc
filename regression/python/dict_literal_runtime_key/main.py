def pairs(k: int, j: int) -> int:
    d = {k: 5, j: 6}
    assert d[j] == 6
    return len(d)


def mixed(k: int) -> int:
    d = {k: 'a', 1: 'b'}
    assert d[1] == 'b'
    return len(d)


assert pairs(1, 1) == 1
assert pairs(1, 2) == 2
assert mixed(1) == 1
assert mixed(2) == 2
