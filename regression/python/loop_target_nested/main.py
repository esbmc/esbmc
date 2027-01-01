pairs = [(3, 1), (1, 2)]
for (a, b), c in zip(pairs, [5, 6]):
    assert c == b + 4
assert a == 1 and b == 2

assert [a + c for (a, b), c in zip(pairs, [5, 6])] == [8, 7]

for first, *rest in zip([1, 2], [3, 4], [5, 6]):
    assert rest == [first + 2, first + 4]

nested = [(3, (1, 4)), (1, (2, 5))]
for x, (y, z) in reversed(nested):
    assert z == y + 3
assert x == 3 and y == 1


def is_late(pair: tuple[tuple[int, int], int]) -> bool:
    return pair[1] > 3


marked = [((1, 2), 3), ((4, 5), 6)]
for (low, high), end in filter(is_late, marked):
    assert end == high + 1
assert low == 4
