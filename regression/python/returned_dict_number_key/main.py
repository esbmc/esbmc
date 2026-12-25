def mk() -> dict:
    return {1: 5}


d = mk()
assert 1.0 in d
assert d[1.0] == 5
assert True in mk()
assert 2.0 not in d
