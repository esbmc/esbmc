# `f` is an int once the comprehension has run, not the second def.
def f(x: int) -> int:
    return x + 1


def f(x: int) -> int:
    return x * 10


ys = [(f := z) for z in [1, 2]]
assert f(1) == 10
