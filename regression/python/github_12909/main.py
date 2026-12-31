# A walrus as an assigned value binds its target once (#12909).
n = 0
x = (n := n + 1)
assert n == 1 and x == 1
