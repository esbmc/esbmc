c = 0


def g(k: int) -> None:
    global c
    c += k


class A:

    def m(self, k: int) -> None:
        global c
        c += k


l = [1, 2]
l[0] = g(3)
assert c == 3
assert l[0] is None


def h(a: A) -> None:
    m = [0, 0]
    m[1] = a.m(4)
    assert c == 7
    assert m[1] is None


h(A())
