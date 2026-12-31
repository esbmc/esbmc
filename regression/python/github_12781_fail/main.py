class A:

    def __add__(self, o):
        return 5


def add(x):
    return x + 1


# add returns what A.__add__ returns, 5.
assert add(A()) == 6
