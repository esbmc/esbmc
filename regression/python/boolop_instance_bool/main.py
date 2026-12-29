from typing import Optional


class C:

    def __init__(self, n: int):
        self.n = n

    def __bool__(self) -> bool:
        return self.n != 0


class L:

    def __init__(self, items: int):
        self.items = items

    def __len__(self) -> int:
        return self.items


def make(n: int) -> C:
    return C(n)


def pick(o: Optional[C], d: C) -> C:
    return o or d


x = C(0)
y = C(1)

# Truth-tested: each operand's truth is its __bool__, or else its __len__.
assert not (x and True)
assert not (x and y)
assert y and True
assert x or y
assert not bool(x and True)
assert bool(y and True)
n = 0
if x and True:
    n += 1
if x or y:
    n += 10
k = 0
while (x and True) or k < 2:
    k += 1
assert n == 10 and k == 2
e = L(0)
f = L(2)
assert not (e and True)
assert e or f

# The value: the operand that decides it.
z = x or y
assert z.n == 1
t = C(2)
w = x or t
assert w.n == 2
v = y and w and x
assert v.n == 0
r = make(0) or make(3)
assert r.n == 3
assert (x or 5) == 5
assert pick(None, y).n == 1
assert pick(x, y).n == 1
assert pick(C(5), y).n == 5
g = e or f
assert g.items == 2
