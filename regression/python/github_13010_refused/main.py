n = 0


def t() -> int:
    global n
    n += 1
    return n


# max() has no single expression to bind, and nothing can be planted ahead.
x = 1 if 0 <= max(t(), t()) <= 9 else 2
assert x == 1 and n == 2
