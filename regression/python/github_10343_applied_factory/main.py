def pair(a, b):
    """The docstring is not part of the result."""
    return lambda x: a * x + b


def shadow(k):
    return lambda k: k


def default(k):
    return lambda x=5: x + k


assert pair(2, 1)(3) == 7
assert pair(pair(1, 1)(1), 1)(3) == 7
assert pair(b=1, a=2)(3) == 7
assert shadow(1)(2) == 2
assert default(1)(2) == 3
