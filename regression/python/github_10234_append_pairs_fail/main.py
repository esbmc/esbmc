def combinations(l):
    result = []
    for x in range(len(l) - 1):
        for y in l[x + 1:]:
            result.append((l[x], y))
    return result


SYSTEM = [([1.0, 2.0], 3.0), ([4.0, 5.0], 6.0)]
PAIRS = combinations(SYSTEM)
s = 0.0
for (([x1, y1], m1), ([x2, y2], m2)) in PAIRS:
    s += x1 * m2
assert s == 7.0
