# An and/or of a str and another type gives one of its operands, not a bool.
def f(t: str):
    return t or True


def g(t: str):
    return t and 5


assert f("b") == True
assert f("") == True
assert g("x") == 5
