# A walrus stored through a list slice binds its target once (#12909).
m = 0
values = [1, 2, 3]
values[0:1] = [(m := m + 1), 8]
assert m == 2
