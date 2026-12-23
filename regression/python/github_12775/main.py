class C:

    def one(self) -> int:
        return 1

    def name(self) -> str:
        return "ab"

    @staticmethod
    def st(a: int, b: int) -> int:
        return a + b


def f(a: int, *, b: int) -> int:
    return a + b


def g(n: int, *, s: str) -> int:
    return n + len(s)


c = C()
assert C.st(b=5, a=c.one()) == 6
assert f(1, b=c.one()) == 2
assert g(1, s=c.name()) == 3
