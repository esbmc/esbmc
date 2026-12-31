from typing import Optional


class Token:
    pass


def untyped(x=None):
    return x in ['a'] + [None]


def text(x: str = None) -> bool:
    return x not in ['a', 'b']


def number(x: int = None) -> bool:
    return x in [0]


def optional(x: Optional[int] = None) -> bool:
    return x in [0, 7]


def instance(x: Token = None) -> bool:
    return x in [None]


assert untyped()
assert untyped('a')
assert not untyped('b')

assert text()
assert not text('a')

assert not number()
assert number(0)

assert not optional()
assert optional(7)

assert instance()
assert None not in [Token()]
