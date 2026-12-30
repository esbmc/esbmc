def bump(row: list[int]) -> None:
    row[0] = 5


m = [[1, 2], [3, 4]]
row = m[0]
row[0] = 9
bump(m[1])
total = 0
for r in m:
    total += r[0]
assert total == 14
