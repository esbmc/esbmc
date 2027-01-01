def count(n):
    k = 0
    while k < n:
        yield k
        k += 1


gen = count(2)
t = 0
for i in range(4):
    try:
        v = next(gen)
        t += v + 1
    except StopIteration:
        t += 10
assert t != 23
