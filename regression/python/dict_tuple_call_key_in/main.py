d = {}
d[tuple([2, 3])] = 7
assert tuple([2, 3]) in d
assert tuple([2]) not in d
