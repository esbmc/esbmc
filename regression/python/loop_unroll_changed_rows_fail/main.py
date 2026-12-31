m = [[1, 2], [3, 4]]
for row in m:
    row[1] = 9
total = 0
for row in m:
    total += row[1]
assert total == 6
