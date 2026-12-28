rows = sorted([[1], [2, 3], [1, 5]], reverse=True)
assert rows[0] == [2, 3]
assert rows[2] == [1, 5]
