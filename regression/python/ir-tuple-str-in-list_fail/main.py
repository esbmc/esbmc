def pair_int_str(s: str) -> str:
    h = [(7, s)]
    t = h[0]
    return t[1]


assert pair_int_str("abc") == "abd"
