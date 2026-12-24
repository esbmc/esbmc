# pow() reads its base before it runs a call in its exponent (#12997).
n = 2


def t() -> int:
    global n
    n += 1
    return n


assert pow(n, t() - 1) != 4
