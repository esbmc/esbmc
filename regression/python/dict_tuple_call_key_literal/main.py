d = {tuple([1]): 6, tuple([2, 3]): 7}
assert d[tuple([2, 3])] == 7
assert d[tuple([1])] == 6
