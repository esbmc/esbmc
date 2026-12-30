c = {1.0}
c.add(5.0)
c.discard(1.0)
n = 0.0
for x in c:
    n += x
assert n == 5.0
