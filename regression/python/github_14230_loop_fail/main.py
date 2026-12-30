xs = [[1], ["ab"], [3]]
for i in range(2):
    xs.pop(0)
assert not (xs[0][0] == 3)
