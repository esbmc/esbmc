from functools import reduce
def f(xs: list[int]) -> int:
    return reduce(lambda a, b: a + b, xs)
assert f([2, 3, 4]) == 10
