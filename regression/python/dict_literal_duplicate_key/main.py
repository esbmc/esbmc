calls = 0


def bump() -> int:
    global calls
    calls += 1
    return calls


d = {1: 5, 2: 7, 1: 6}
assert len(d) == 2 and d[1] == 6
assert list(d.keys()) == [1, 2]

e = {1: 5, 1.0: 6, True: 8}
assert len(e) == 1 and e[1] == 8

s = {'a': 1, 'a': 2}
assert len(s) == 1 and s['a'] == 2

f = {1: bump(), 1: bump()}
assert calls == 2 and f[1] == 2
