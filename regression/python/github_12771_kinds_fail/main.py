# Each kind of element is read once, in source order (#12771).
class Box:

    def __init__(self, v: int) -> None:
        self.v = v


n = 1
u = (1, 2)
xs = [1, 2]
box = Box(1)


def bump() -> int:
    global n, u, xs, box
    n = n + 1
    u = (10, 20)
    xs = [10]
    box = Box(10)
    return 0


def pair() -> tuple[int, int]:
    return n, bump()


def grow_xs() -> int:
    xs.append(7)
    return 0


def local() -> int:
    k = 1

    def grow() -> int:
        nonlocal k
        k = 10
        return 0

    t = (k, grow())
    return t[0]


held = (u, xs, box, bump())
assert held[0] == (1, 2)
assert len(held[1]) == 2
assert held[2].v == 1
assert (n, bump(), n, (bump(), n), n) == (2, 0, 3, (0, 4), 4)
assert pair() == (4, 0)
assert local() == 10

# A list is held by reference, so a change to it is still seen.
same = (xs, grow_xs())
assert len(same[0]) == 2 and same[0][1] == 7
assert (n, bump() if n == 5 else 1) == (5, 0)
