# #13475: the set is {None, "q"}, so the assertion fails.
n = 0


def f() -> str | None:
    global n
    n += 1
    return None if n == 1 else "q"


assert len({f(), f()}) == 1
