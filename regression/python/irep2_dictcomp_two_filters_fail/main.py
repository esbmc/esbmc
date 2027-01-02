xs = [1, 2, 3, 4]
d = {x: x for x in xs if x > 1 if x < 4}
assert len(d) == 2

stop = 5
e = {i: i for i in range(1, stop) if i > 1 if i < 4}
assert len(e) == 4
