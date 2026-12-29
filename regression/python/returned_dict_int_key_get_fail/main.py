def mk() -> dict:
    return {1.0: 5}


x = mk()
assert x[1] != 5
