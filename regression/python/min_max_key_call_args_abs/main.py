def ident(x: int) -> int:
    return x


# Only key=len is applied to call results; key=abs is still dropped.
assert max(ident(3), ident(-5), key=abs) == -5
