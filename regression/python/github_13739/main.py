# #13739: a nested `global x` names the module's x, not the enclosing local.
x = 1


def outer() -> int:
    x = 5

    def inner() -> int:
        global x
        seen = x
        x = 7
        return seen

    assert inner() == 1
    return x


assert outer() == 5
assert x == 7
