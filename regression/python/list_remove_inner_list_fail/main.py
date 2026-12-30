rows = [[1], [2, 3]]
rows.remove([2, 3])
assert len(rows) == 1
assert rows == [[2, 3]]
