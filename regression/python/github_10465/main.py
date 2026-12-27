# #10465: min() and max() over a name bound to a mixed literal keep each type.
l = [2.5, 1, -3]
m = max(l)
n = min(l)
assert m == 2.5 and type(m) is float
assert n == -3 and type(n) is int
