dims = [("n", ), ()]
empty = 0
for core in dims:
    if not core:
        empty += 1
assert empty == 1
