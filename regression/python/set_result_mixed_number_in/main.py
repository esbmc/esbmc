a = {1} | {2.0}
d = {1, 2.0} - {5}
assert 1.0 in a - {2}
assert 1.0 in d and 2 in d
