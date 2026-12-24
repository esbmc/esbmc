def check(p: bool, q: bool) -> bool:
    a: bool = p ^ q
    assert a or not a
    return a
