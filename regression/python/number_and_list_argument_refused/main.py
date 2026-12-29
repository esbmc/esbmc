def f(a):
    if not isinstance(a, list):
        return 1
    return len(a)


assert f(7) == 1
assert f([1, 2]) == 2
