def f(a):
    if not isinstance(a, list):
        return 1
    return len(a)


assert f(a=7) == 1
assert f(a=[1, 2]) == 2
