from enum import Enum

c = 0


def t() -> int:
    global c
    c += 1
    return c


def s() -> str:
    global c
    c += 1
    return "ab"


class K:
    a = b = t()
    u = v = s()


class L:
    w = s()
    x = w


class Color(Enum):
    A = B = t()
    C = 9


assert c == 4
assert K.a == 1 and K.b == 1
assert K.u == "ab" and K.v == "ab"
assert L.x == "ab"
assert Color.A.value == 4 and Color.B.value == 4
n = 0
for m in Color:
    n += 1
assert n == 2
k = K()
assert k.a == k.b
