# A tuple read out of a list that also holds other types.
xs = [(1, 2), 5]
first = xs.pop(0)
assert first[1] == 2
assert first[0] == 2
