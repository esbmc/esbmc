def mk() -> dict:
    return {1: 5, 2: 7}


d = mk()
assert d[1] + d[2] == 12
