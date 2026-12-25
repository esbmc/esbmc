# A tuple element keeps the value it has before a later element's call (#12771).
n = 1


def bump() -> int:
    global n
    n = 10
    return 0


assert (n, bump()) == (10, 0)
