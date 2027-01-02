caught = 0
x = [1, 2]
try:
    x.remove(5)
except ValueError as e:
    assert str(e) == "list.remove(x): x not in list"
    caught += 1
try:
    "abc".index("z")
except ValueError as e:
    assert str(e) == "substring not found"
    assert len(str(e)) == 19
    caught += 1
zero = len(x) - 2
try:
    caught = 1 // zero
except ZeroDivisionError as e:
    assert str(e) != "substring not found"
    caught += 1
assert caught == 3
