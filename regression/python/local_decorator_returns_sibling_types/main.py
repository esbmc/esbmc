import random


def outer(replace):
    def dec(f):
        if replace:
            return alt
        return f

    def alt():
        return 42

    @dec
    def inner():
        return "inner"

    return inner()


replace = random.random() < 0.5
r = outer(replace)
if replace:
    assert isinstance(r, int) and r == 42
else:
    assert isinstance(r, str) and r == "inner"
