def double(x):
    return x * 2


def verificar(n: int):
    assert double(1) == 2
    assert double(1.5) == 3.5


verificar(3)
