def invert():
    y = ~True
    return y


def negate():
    return -True


def negation(x: int):
    y = not x
    return y


assert not isinstance(invert(), bool)
assert invert() == -2
assert negate() == -1
assert isinstance(negation(3), bool)
assert negation(0)
