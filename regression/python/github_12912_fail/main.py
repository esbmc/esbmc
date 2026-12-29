# The left tuple is read before a call on the right runs (#12912).
n = 1


def bump() -> int:
    global n
    n = 10
    return 0


assert (n, 0) == (10, bump())
