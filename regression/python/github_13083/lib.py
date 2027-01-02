def deco(f):
    return f


def abs_(v: int) -> int:
    return 7


@deco
def min(a: int, b: int) -> int:
    return a + b
