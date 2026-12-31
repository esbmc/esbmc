from collections import Counter as C

c = C()
c["x"] += 1
assert c["x"] == 1
assert c["y"] == 0

d = C("aab")
assert d["a"] == 2
assert d["b"] == 1
