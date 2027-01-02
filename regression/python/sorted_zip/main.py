p = sorted(zip([2, 1], [5, 6]))
assert p == [(1, 6), (2, 5)]
q = sorted(zip([2, 1], [5, 6]), reverse=True)
assert q == [(2, 5), (1, 6)]
