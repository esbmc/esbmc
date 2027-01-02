from typing import Optional, Union


class A:
    pass


def f(a: A, b: Optional[A], c: Optional[int], d: list[int], e: Union[int, str]) -> None:
    pass


f(A(), A(), 3, [1], 2)
f(A(), None, None, [], "s")
