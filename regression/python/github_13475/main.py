# #13475: a set display keeps a None and a str returned as str | None.
n = 0


def f() -> str | None:
    global n
    n += 1
    return None if n == 1 else "q"


assert len({f(), f()}) == 2
assert len({f(), f()}) == 1
