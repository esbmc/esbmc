import math


def int(text: str) -> str:
    return text + "!"


def float(a: int) -> int:
    return a + 1


def str(x: int) -> int:
    return x * 2


def bool(x: int) -> int:
    return x - 1


def complex(a: int, b: int) -> int:
    return a + b


assert int("7") == "7!"
x = float(1)
assert x == 2
y = str(3)
assert y == 6
z = bool(3)
assert z == 2
c = complex(1, 2)
assert c == 3
# math.floor calls the builtin int, which the def above does not shadow.
assert math.floor(2.5) == 2


def g() -> None:
    assert complex(2, 3) == 5


g()
