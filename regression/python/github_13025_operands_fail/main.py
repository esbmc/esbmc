# An operand is read before a comprehension in a later one runs (#13025).
n = 0


def t() -> int:
    global n
    n += 1
    return n


assert n * 10 + len([t() for i in range(1)]) == 11
