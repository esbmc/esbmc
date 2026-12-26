import operator
from operator import index


def f(n: int) -> int:
    return operator.index(n) + 1


assert operator.index(3) == 3
assert operator.index(True) == 1
assert index(-2) == -2
assert f(4) == 5
try:
    operator.index(2.5)
    assert False
except TypeError:
    pass
