s = {1, 2}
s.add(2.0)
s.add(True)
s.add(3.0)
assert len(s) == 3

s.discard(True)
s.discard(7)
assert len(s) == 2
assert 3 in s

t = {1.0, 2.5}
t.discard(1)
assert len(t) == 1
