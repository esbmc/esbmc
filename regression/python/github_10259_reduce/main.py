from functools import reduce


def add(a: int, b: int) -> int:
    return a + b


def total(xs: list[int]) -> int:
    return reduce(add, xs) + reduce(lambda a, b: a * b, xs, 1)


assert total([1, 2, 3]) == 12
