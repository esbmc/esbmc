# A bytes rebound to one of another length keeps the values read before (#13014).
def local() -> int:
    b = b"abc"
    first = b[0]
    b = b"pqrst"
    return first + b[4]


def other() -> int:
    c = b"unrelated"
    return len(c)


class A:

    def __init__(self) -> None:
        self.base = 10

    def grow(self) -> int:
        b = b"abc"
        n = len(b)
        b = b"pqrst"
        return n * self.base + len(b)


a = b"abc"
x = a[0]
a = b"pqrst"
y = a[4]
a = b"z"
assert x == 97 and y == 116 and a[0] == 122
assert len(a) == 1

c = b"abcde"
n = len(c)
held = c
c = c[1:3]
assert n == 5 and held[4] == 101
assert c[0] == 98 and len(c) == 2
c = c + b"xy"
assert c[1] == 99 and c[3] == 121
z = c[3]
c += b"!"
assert z == 121 and c[4] == 33 and len(c) == 5

assert local() == 97 + 116
assert other() == 9
assert A().grow() == 35

d = b"abc"
d = b"pqrst"
for i in range(1):
    d = b"uvwxy"
assert d[0] == 117 and len(d) == 5
