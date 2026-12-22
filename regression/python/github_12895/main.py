# Each call runs the def that bound the name last (#12895).
def f():
    return 1


x = f()


def f():
    return 2


assert (x, f()) == (1, 2)
