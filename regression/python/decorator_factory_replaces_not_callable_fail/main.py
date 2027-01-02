import random


def make_dec(replace):
    def dec(f):
        if replace:
            return 3
        return f
    return dec


replace = random.random() < 0.5


@make_dec(replace)
def g():
    return "g"


a = g()
assert not replace
assert a == "g"
