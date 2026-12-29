from collections import Counter

c = Counter()
for x in [i for i in range(3)]:
    c[x] += 1
assert c[1] == 2
