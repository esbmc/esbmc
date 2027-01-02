# A str operand is neither an integer nor convertible to one.
def f(s: str) -> str:
    return chr(s)


f("a")
