# A float is no member of the union.
from typing import Union


class A:
    pass


def f(x: Union[A, list[int], int]) -> int:
    return 1


x = nondet_float()

assert f(x) == 1
