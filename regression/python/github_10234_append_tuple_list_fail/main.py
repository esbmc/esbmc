# #10234: a list pattern over tuples built by append takes the list's element type.
P = []
P.append(([1.0, 2.0], 3.0))
s = 0.0
for ([x, y], m) in P:
    s += x * m
assert s == 4.0
