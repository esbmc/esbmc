def combinations(l):
    result = []
    for y in l[1:]:
        result.append((l[0], y))
    return result

P = combinations([(1, 3), (4, 6)])

def energy(pairs=P):
    for (x1, m1), (x2, m2) in pairs:
        return x1 * m2
    return 0

assert energy() == 7
