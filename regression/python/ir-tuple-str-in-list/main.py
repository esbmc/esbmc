def pair_int_str(s: str) -> str:
    h = [(7, s)]
    t = h[0]
    assert t[0] == 7
    return t[1]


def pair_str_int(s: str) -> int:
    h = [(s, 9)]
    t = h[0]
    assert t[0] == "abc"
    return t[1]


assert pair_int_str("abc") == "abc"
assert pair_str_int("abc") == 9
