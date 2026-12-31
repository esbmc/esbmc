def mk() -> dict:
    return {1: 5}


def f() -> int:
    d = mk()
    return d[1]


assert f() == 6
