# A walrus stored in a list item runs once, before the target's index is read
# or raises IndexError (#12909).
n = 0
items = [0]
try:
    items[5] = (n := n + 1)
except IndexError:
    n += 10
assert n == 11

i = 9
values = [1, 2, 3]
values[i] = (i := 2)
assert values[2] == 2

m = 0
values[0:1] = [(m := m + 1), 8]
assert m == 1 and values[0] == 1 and values[1] == 8
