from typing import Optional, Union


class B:
    pass


class A:
    pass


def f(a: A, b: Optional[A], c: Optional[int], d: list[int], e: Union[int, str]) -> None:
    pass


b = B()
f(b, A(), 3, [1], 2)
assert isinstance(b, A)
