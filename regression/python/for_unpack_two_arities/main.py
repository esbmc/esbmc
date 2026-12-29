def untyped(triples, pairs):
    total = 0
    for (a, b) in pairs:
        total += b
    for (x, y, z) in triples:
        total += z
    return total


def typed(triples: list[tuple[int, int, int]], pairs: list[tuple[int, int]]) -> int:
    total = 0
    for (a, b) in pairs:
        total += b
    for (x, y, z) in triples:
        total += z
    return total


assert untyped([(1, 2, 3)], [(4, 5)]) == 8
assert typed([(1, 2, 3)], [(4, 5)]) == 8


def via_enumerate(triples, pairs):
    total = 0
    for i, (a, b) in enumerate(pairs):
        total += b
    for i, (x, y, z) in enumerate(triples):
        total += z
    return total


def keep(item) -> bool:
    return True


def via_filter(triples, pairs):
    total = 0
    for (a, b) in filter(keep, pairs):
        total += b
    for (x, y, z) in filter(keep, triples):
        total += z
    return total


def via_reversed(triples, pairs):
    total = 0
    for (a, b) in reversed(pairs):
        total += b
    for (x, y, z) in reversed(triples):
        total += z
    return total


assert via_enumerate([(1, 2, 3)], [(4, 5)]) == 8
assert via_filter([(1, 2, 3)], [(4, 5)]) == 8
assert via_reversed([(1, 2, 3)], [(4, 5)]) == 8
