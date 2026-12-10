# Issue #10234: nested list targets take their element type from the
# annotation of the tuple they unpack.
def g(S: list[tuple[tuple[list[float], float], tuple[list[float], float]]]) -> float:
    s = 0.0
    for (([x1, y1], m1), ([x2, y2], m2)) in S:
        s += x1 * m2 + y2
    return s


assert g([(([1.0, 2.0], 3.0), ([4.0, 5.0], 6.0))]) == 11.0
