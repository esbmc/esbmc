c = {1.0}
c.update({5.0})
n = 0.0
for x in c:
    n += x
assert n == 2.0
