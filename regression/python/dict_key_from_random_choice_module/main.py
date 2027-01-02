import random

D = {"a": 1, "b": 2}
k = random.choice(list(D.keys()))
assert D[k] > 0
