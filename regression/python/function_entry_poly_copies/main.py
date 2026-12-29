def double(x):
    return x * 2


def verificar(n: int):
    assert double(1) == 2
    assert double(1.5) == 3.0
    if 0 <= n <= 5:
        assert double(n) == 2 * n
        assert double(0.25) == 0.5


verificar(3)
