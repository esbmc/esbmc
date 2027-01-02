def f(c: bool) -> bool:
    w = [1, 2] if c else ['a']
    x = w[0]
    return x == 'a'


assert f(True)
