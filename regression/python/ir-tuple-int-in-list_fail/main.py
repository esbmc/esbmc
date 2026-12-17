def pair_str_int(s: str) -> int:
    h = [(s, 9)]
    t = h[0]
    return t[1]


assert pair_str_int("abc") == 8
