from collections import Counter

c = Counter()
t = (1, 2)
for x in t:
    c[x] += 1
assert c[1] == 2
