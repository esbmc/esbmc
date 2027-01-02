from collections import Counter

c = Counter()
t: tuple[int, int] = (1, 1)
for x in t:
    c[x] += 1
assert c[1] == 1
