def f(a):
    if not isinstance(a, (tuple, list)):
        a = [a]
    return len(a)


assert f(7) == 1
assert f([1, 2]) == 2
