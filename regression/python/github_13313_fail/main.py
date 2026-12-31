c = 0


def nx() -> int:
    global c
    c += 1
    return c


n = 0
for i in range(nx() + 2):
    n += 1
    if n == 5:
        break
assert n == 3
assert n == 5
