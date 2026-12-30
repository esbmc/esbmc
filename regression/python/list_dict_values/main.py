rows = [{"a": 2}, {"a": 3}]
row = rows[1]
value = row["a"]
assert value == 3

total = 0
for r in rows:
    count = r["a"]
    total += count
assert total == 5
