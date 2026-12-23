from lib import f as g

assert g("ab")
assert not g("cd")


def f(x):
    return False
