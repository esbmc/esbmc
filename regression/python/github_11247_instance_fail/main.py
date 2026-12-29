# Issue #11247: an unpacked class attribute is also a per-instance member.
T = (1, 2)
S = ("a", "b")


class P:
    A, B = T
    C, D = S


def read_a(p: P) -> int:
    return p.A


def bump_b(p: P) -> None:
    p.B += 1


x = P()
assert read_a(x) == 1 and x.D == "b"
x.A = 9
bump_b(x)
assert read_a(x) == 1
assert x.B == 3 and P.B == 2
