from collections import Counter

c = Counter()
t = (1, 2)
for x in t:
    c[x] += 1
u: tuple[int, int] = (2, 3)
for x in u:
    c[x] += 1
assert c[1] == 1 and c[2] == 2 and c[3] == 1

s = Counter()
w = ('a', 'b')
for k in w:
    s[k] += 1
assert s['a'] == 1 and s['z'] == 0


def count(k: int) -> int:
    d = Counter()
    v: tuple[int, int] = (k, k)
    for y in v:
        d[y] += 1
    return d[k]


assert count(5) == 2
