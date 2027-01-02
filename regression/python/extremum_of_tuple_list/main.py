pairs = [(1, 2), (3, 1), (2, 9)]
best = max(pairs)
assert best == (3, 1)
assert min(pairs) == (1, 2)
assert pairs[1] == (3, 1)

costs = [(2.5, 1), (2.5, 4), (0.5, 9)]
assert max(costs) == (2.5, 4)

assert max([[1, 2], [1, 3]]) == [1, 3]
