# Issue #10234: a list two tuple levels inside a list keeps its object.
S = [(([1.0, 2.0], 3.0), ([4.0, 5.0, 6.0], 7.0))]
t = S[0]
u = t[1]
q = u[0]
assert len(q) == 3 and q[2] == 6.0
