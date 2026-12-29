from collections import Counter

c = Counter()
for x in {1, 2}:
    c[x] += 1
assert c[1] == 1 and c[2] == 1
