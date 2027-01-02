from collections import Counter as C

c = C()
c["x"] += 1
assert c["x"] != 1
