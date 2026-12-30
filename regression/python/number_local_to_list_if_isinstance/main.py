def f(n: int):
    x = n
    if not isinstance(x, (tuple, list)):
        x = [x]
    return len(x)


assert f(3) == 1
