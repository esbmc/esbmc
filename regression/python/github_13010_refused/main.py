n = 0


def t() -> int:
    global n
    n += 1
    return n


# max() has no single expression to bind, and nothing can be planted ahead of
# an arm of a conditional expression.
x = 2 if n else 0 <= max(t(), t()) <= 9
assert x == 1 and n == 2
