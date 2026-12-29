# Each call runs the def that bound the name last (#12895).
def f():
    return 1


x = f()


def g():
    return f()


def k(v: int = 3) -> int:
    return v


def f():
    return 2


assert (x, f(), g(), k()) == (1, 2, 2, 3)
