def larger(p: bool, q: bool) -> bool:
    return max(p, q)


assert larger(False, True)
assert not larger(False, False)
