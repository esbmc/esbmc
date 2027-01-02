t = (1, 2)
xs = [1, 2]
i: int = 3
f: float = 1.5

raised: int = 0
try:
    a = t + i
except TypeError:
    raised = raised + 1
try:
    b = t + f
except TypeError:
    raised = raised + 1
try:
    c = xs + i
except TypeError:
    raised = raised + 1
try:
    d = xs + f
except TypeError:
    raised = raised + 1
assert raised == 4
