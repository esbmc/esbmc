class C:

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n


class D(C):
    pass


class B:

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return 0


def empty(c: C) -> bool:
    return not c


x = C(0)
assert not bool(x)
assert not x
if x:
    assert False
assert bool(C(3))

items = [C(0), C(2)]
assert not bool(items[0])
y = items[1]
if not y:
    assert False

c = C(3)
k = 0
while c:
    c.n -= 1
    k += 1
assert k == 3

assert empty(C(0))
assert not empty(D(1))
assert bool(B())
