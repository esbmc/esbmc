# #10234: a list read from a tuple variable takes the type its literal held.
t = ([1.0, 2.0], 3.0)
x, y = t[0]
assert x + y == 3.0
