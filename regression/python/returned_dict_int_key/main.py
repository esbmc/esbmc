def mk() -> dict:
    return {1.0: 5}


def mk_bool() -> dict:
    return {True: 7}


assert 1 in mk()
x = mk()
assert 1 in x
assert x[1] == 5
assert 1 in mk_bool()


def has_one() -> bool:
    y = mk()
    return 1 in y


assert has_one()
