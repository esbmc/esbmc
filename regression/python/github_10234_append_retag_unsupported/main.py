# #10234: the list inside the tuple holds ints by the time it is read, not the
# floats its tuple was built with, so the inferred type is refused.
L = [1.0, 2.0]
P = []
P.append((L, 3.0))
L.pop()
L.pop()
L.append(7)
L.append(8)
s = 0.0
for ([x, y], m) in P:
    s += x * m
assert s == 21.0
