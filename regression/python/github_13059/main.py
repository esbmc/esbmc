class C:

    def m(self) -> int:
        from lib import h
        return h()


def g(c: bool) -> int:
    if c:
        from lib import f
        return f()
    return 0


assert g(True) == 2
assert g(False) == 0
assert C().m() == 4
