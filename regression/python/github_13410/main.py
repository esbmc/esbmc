n = 0


def t() -> int:
    global n
    n += 1
    return n


x = 5 if n == 0 else len([t() for i in range(1)])
assert x == 5 and n == 0

y = len([t() for i in range(2)]) if n == 0 else 7
assert y == 2 and n == 2

b = n == 0 and len([t() for i in range(1)]) > 0
assert not b and n == 2

c = n == 2 or len([t() for i in range(1)]) > 0
assert c and n == 2
