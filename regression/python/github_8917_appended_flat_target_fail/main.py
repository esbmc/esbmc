def combinations(l):
    result = []
    for y in l[1:]:
        result.append((l[0], y))
    return result

P = combinations([(1, 3), (4, 6)])

def energy(pairs=P):
    for a, b in pairs:
        return a[0] * b[1]
    return 0

assert energy() == 7
