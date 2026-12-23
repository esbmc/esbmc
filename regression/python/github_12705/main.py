l = [1, 2, 3]
caught = False
try:
    l.pop(len(l))
except IndexError:
    caught = True
assert caught and len(l) == 3

m = [1, "a", 2.5]
x = m.pop(-2)
assert x == "a"
y = m.pop(0)
assert y == 1
