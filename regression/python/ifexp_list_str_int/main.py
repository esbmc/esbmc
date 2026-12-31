def f(c: bool) -> bool:
    w = [1, 2] if c else ['a']
    x = w[0]
    return x == 'a'


def n(c: bool) -> int:
    w = [1, 2] if c else ['a']
    return len(w)


assert f(False) and not f(True)
assert n(False) == 1 and n(True) == 2
