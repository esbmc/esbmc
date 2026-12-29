xs = [1, 2]
i = 0.5
caught = False
try:
    y = xs[i]
except TypeError:
    caught = True
assert caught
