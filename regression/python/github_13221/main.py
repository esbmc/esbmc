# #13221: a walrus in a later term of a chained comparison runs after the terms before it, and only if their pairs hold.
n = 1
r = 5 < n < (n := 9)
assert not r
assert n == 1
m = 1
assert 0 < m < (m := 5)
assert m == 5


def f(k: int) -> bool:
    return 0 < k < (k := 5)


assert f(1)
assert not f(7)
