from collections import Counter

c = Counter()
s = {1, 2}
for x in s:
    c[x] += 1
assert c[2] == 0
