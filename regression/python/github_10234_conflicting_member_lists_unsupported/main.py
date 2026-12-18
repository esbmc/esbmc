# #10234: the lists of these tuples hold ints in one and floats in the other,
# so no element type is guessed for them.
P = []
P.append(([1, 2], 3.0))
P.append(([1.5, 2.5], 3.0))
s = 0.0
for ([x, y], m) in P:
    s += x * m
assert s == 7.5
