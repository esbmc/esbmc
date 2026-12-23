# The import binds `f` inside `g` only, over the def of the module (#12896).
def f():
    return 1


def g():
    from lib import f
    return f()


assert g() == 2
assert f() == 1
