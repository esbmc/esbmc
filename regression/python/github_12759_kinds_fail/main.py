# Arguments are evaluated once each, in source order (#12759).
class Box:

    def __init__(self) -> None:
        self.v = 1

    def set(self) -> int:
        self.v = 10
        return 0


def add(a: int, b: int) -> int:
    return a + b


def pick(a: str, b: int) -> str:
    return a


def first(t: tuple[int, int], b: int) -> int:
    return t[0] + b


n = 1
s = "ab"
t = (1, 2)
xs = [1, 2]
box = Box()


def bump() -> int:
    global n, s, t
    n = n + 1
    s = "yz"
    t = (10, 20)
    xs[0] = 10
    return 0


assert first(t, bump()) == 1
assert add(n + 1, len([bump(), 2])) == 5
n = 1
assert n == 1 and add(n, bump()) == 1
s = "ab"
assert pick(s, bump()) == "yz"
xs[0] = 1
assert add(xs[0], bump()) == 1
assert add(box.v, box.set()) == 1


def local() -> int:
    k = 1

    def grow() -> int:
        nonlocal k
        k = 10
        return 0

    return add(k, grow())


assert local() == 1
