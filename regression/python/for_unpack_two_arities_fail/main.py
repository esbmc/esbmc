def untyped(triples, pairs):
    total = 0
    for (a, b) in pairs:
        total += b
    for (x, y, z) in triples:
        total += z
    return total


assert untyped([(1, 2, 3)], [(4, 5)]) == 7
