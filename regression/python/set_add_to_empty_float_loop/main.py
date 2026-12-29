c = set()
c.add(2.5)
c.add(3.5)
n = 0.0
for x in c:
    n += x
assert n == 6.0
