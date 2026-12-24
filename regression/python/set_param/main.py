def shrink(s: set) -> int:
    s.add(3)
    s.discard(1)
    return len(s)


def same(s: set) -> bool:
    return s == {2, 1} and s != [1, 2]


t = {1, 2}
assert same(t)
assert shrink(t) == 2
assert t == {2, 3}
