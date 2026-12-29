# Issue #10234: a list unpacked from an annotated tuple keeps its element type.
def g(S: list[tuple[list[float], float]]) -> float:
    s = 0.0
    for (p, m) in S:
        [a, b] = p
        s += p[0] * m + b
    return s


assert g([([1.0, 2.0], 3.0), ([4.0, 5.0], 6.0)]) == 34.0
