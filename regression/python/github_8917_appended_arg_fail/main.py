def combinations(l):
    result = []
    for y in l[1:]:
        result.append((l[0], y))
    return result

def energy(pairs):
    for (x1, m1), (x2, m2) in pairs:
        return x1 * m2
    return 0

assert energy(combinations([(1, 3), (4, 6)])) == 7
