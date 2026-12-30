dims = [(1, ), (2, 3)]
total = 0
for i in range(2):
    total += len(dims[i])
assert total == 2
