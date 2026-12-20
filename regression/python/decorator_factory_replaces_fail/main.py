import random


def make_dec(replace):
    def alt():
        return 42

    def dec(f):
        if replace:
            return alt
        return f
    return dec


replace = random.random() < 0.5


@make_dec(replace)
def g():
    return "g"


a = g()
if replace:
    assert a == "g"
else:
    assert a == "g"
