# A function returns an attribute that holds a str or an int by path (#8974).
class A:

    def __init__(self):
        self.b = "s"


def run(c):
    a = A()
    if c:
        a.b = 1
    return a.b


assert run(True) == 1
assert run(False) == "s"


class B:

    def __init__(self):
        self.v = 1


def make_b():
    return B()


def get_v():
    o = make_b()
    return o.v


assert get_v() == 1
