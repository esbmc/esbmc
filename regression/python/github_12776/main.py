# A call passed to an Optional parameter runs once and its value is wrapped,
# whether passed by keyword or by position (#12776).
n = 0


def t() -> int:
    global n
    n += 1
    return n


def f(a: int | None = None, b: int | None = None) -> int:
    r = 0
    if a is not None:
        r += a
    if b is not None:
        r += b * 10
    return r


def g(b: int | None) -> int:
    if b is None:
        return 0
    return b


class D:

    def get(self, b: int | None = None) -> int:
        if b is None:
            return 0
        return b


assert f(b=t()) == 10
assert f(t(), t()) == 32
assert g(t()) == 4
assert D().get(b=t()) == 5
assert n == 5
