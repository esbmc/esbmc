def bits(value: int, mask: int) -> str:
    try:
        value / 2 & mask
    except TypeError:
        return "raised"
    return "no error"


assert bits(6, 1) == "raised"
number = 1.5
number = 6
number &= 3
assert number == 2

raised = 0
text = "abc"
try:
    found = 97 in text
except TypeError:
    raised += 1
try:
    less = {1: 2} < {1: 3}
except TypeError:
    raised += 1
try:
    both = {1} | [2]
except TypeError:
    raised += 1
try:
    joined = range(2) + range(3)
except TypeError:
    raised += 1
assert raised == 4

# The views of a dict have the operators of a set.
table = {1: 2}
assert len(table.keys() & [1]) == 1 and len(table.keys() - [1]) == 0
keys = table.keys()
assert len(keys - [1]) == 0

assert "a" in text and 6 & 3 == 2 and {1} | {2} == {1, 2}
