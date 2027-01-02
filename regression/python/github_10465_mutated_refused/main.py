# #10465: a named mixed list changed after its literal is still refused.
l = [2.5, 1]
l.append(0)
s = sorted(l)
assert s[0] == 0 and type(s[0]) is int
