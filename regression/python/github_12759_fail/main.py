# An argument keeps the value it has before a later argument's call (#12759).
n = 1


def bump():
    global n
    n = 10
    return 0


def add(a, b):
    return a + b


assert add(n, bump()) == 10
