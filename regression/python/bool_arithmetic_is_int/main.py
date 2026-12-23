import random


def count(x: int, y: int, z: int) -> int:
    return (x > 0) + (y > 0) + (z > 0)


def add(a, b):
    return a + b


a = True
b = a + a
assert b == 2
assert a - a - a == -1
assert a * a + a * a == 2
assert (a + a) // a == 2
assert -a + False == -1
assert count(1, 2, 3) == 3
assert add(True, True) == 2
assert [a + a, 0][0] == 2

x = random.randint(-5, 5)
y = random.randint(-5, 5)
total = (x > 0) + (y > 0)
assert 0 <= total and total <= 2
assert (total == 2) == (x > 0 and y > 0)
