raised = 0
pair = (1, 2)
try:
    first = pair["0"]
except TypeError:
    raised += 1
try:
    known = isinstance(5, 5)
except TypeError:
    raised += 1
try:
    text = "abc".replace("a", None)
except TypeError:
    raised += 1
assert raised == 3

assert pair[0] == 1 and pair[-1] == 2
assert pair[True] == 2 and pair[False] == 1
last = pair[0] == 1
assert pair[last] == 2
assert isinstance(5, int) and not isinstance(5, (str, float))
assert "abc".replace("a", "x") == "xbc"
