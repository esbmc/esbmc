def label(a: int, b: int) -> str:
    return "{0} {}".format(a, b)


try:
    s = label(1, 2)
except TypeError:
    pass
