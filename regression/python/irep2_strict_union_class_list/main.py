# The parameter accepts a member of its union that is a class or a list.
from typing import Union


class A:
    pass


def f(x: Union[A, list[int], int]) -> int:
    return 1


assert f(A()) == 1
assert f([1, 2]) == 1
assert f(3) == 1
