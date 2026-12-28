# #10465: sorted() over a name bound to a mixed literal keeps the int an int.
l = [2.5, 1]
s = sorted(l)
assert type(s[0]) is float
