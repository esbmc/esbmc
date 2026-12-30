def f(n: int):
    x = n
    if not isinstance(x, (tuple, list)):
        x = [x]
    return x[0]


assert f(3) == 4
