n = 0


def idx() -> int:
    global n
    n += 1
    return 0


ls = [7]
x = ls[idx()]
assert n > 1
