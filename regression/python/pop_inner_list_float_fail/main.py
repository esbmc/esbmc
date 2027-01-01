rows: list[list[float]] = [[1.5], [2.5]]
row = rows.pop()
x = row[0]
assert x != 2.5
