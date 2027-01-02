def ident(x: int) -> int:
    return x


# key=abs over call results falls back to the natural order, which picks
# the same operand here.
assert max(ident(5), ident(-3), key=abs) == 5
