rows = [[1], [2, 3]]
rows.remove([2, 3])
assert rows == [[1]]
try:
    rows.remove([2, 3])
    assert False
except ValueError:
    pass
