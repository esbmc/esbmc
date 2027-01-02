# pow() evaluates its base, then its exponent, once each (#12997).
class Box:

    def __init__(self) -> None:
        self.v = 2

    def grow(self) -> int:
        self.v = 5
        return 2


n = 2
x = 1.5
xs = [3, 4]
box = Box()


def bump() -> int:
    global n, x
    n = n + 1
    x = 9.0
    xs[0] = 10
    return 2


assert pow(n, bump()) == 4
assert n == 3
assert pow(bump(), n) == 16
assert n == 4
x = 1.5
assert pow(x, bump()) == 2.25
xs[0] = 3
assert pow(xs[0], bump()) == 9
assert pow(box.v, box.grow()) == 4


def local() -> int:
    k = 3

    def rebind() -> int:
        nonlocal k
        k = 10
        return 2

    return pow(k, rebind())


assert local() == 9
n = 2
assert (pow(n, bump()) if n == 2 else 0) == 4
assert pow(1j, 2) == -1
