# A list[int] parameter reads an int of a mixed int/float literal, which
# construction stores as a float, as the int it is (#10970).
def first(xs: list[int]) -> int:
    return xs[0]


xs = [1, 1.0]
assert first(xs) == 1
assert first([3, 4]) == 3
