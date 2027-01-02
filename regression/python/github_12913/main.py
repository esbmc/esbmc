g = lambda: (1, 2)
assert g()[0] == 1

f = lambda x: (x, x + 1)
t = f(3)
assert t[1] == 4

k = lambda: (1, "a")
assert k()[1] == "a"
