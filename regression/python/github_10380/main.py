def squares(n):
    while True:
        yield n * n
        n += 1
g = squares(1)
total = 0
for i in range(3):
    total += next(g)
assert total == 14
