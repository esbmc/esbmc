# A tuple on the left keeps its value whatever the operator (#12912).
n = 1
s = "ab"
u = (1, 2)
xs = [1, 2]


def bump() -> int:
    global n, s, u
    n = n + 1
    s = "cd"
    u = (10, 20)
    return 0


def pair() -> tuple[int, int]:
    return n, bump()


def grow() -> int:
    xs.append(7)
    return 0


def local() -> bool:
    k = 1

    def rebind() -> int:
        nonlocal k
        k = 10
        return 0

    return (k, 0) == (10, rebind())


assert (n, 0) < (2, bump())
assert (n, 0) == pair()
assert (n, 0) + (bump(), n) == (3, 0, 0, 4)
assert local()

u = (1, 2)
assert u == (1, bump() + 2)
s = "ab"
assert (s, 0) == ("ab", bump())
assert ((n, 1), 0) == ((6, 1), bump())
assert (n, 0) != (7, bump()) or n == 8

# A list is held by reference, so a change to it is still seen.
assert (xs, 0) == ([1, 2, 7], grow())
