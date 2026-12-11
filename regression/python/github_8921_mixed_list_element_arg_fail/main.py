def check(t):
    assert t == '-'


def show(t):
    return t


def f(tokens):
    for token in tokens:
        if not isinstance(token, float):
            check(token)
            assert show(token) == '+'


f([3.0, '+'])
f(['+', 2.5])
