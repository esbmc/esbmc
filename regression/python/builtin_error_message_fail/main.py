x = [1, 2]
try:
    x.remove(5)
except ValueError as e:
    assert str(e) == "list.remove(x): x not in lisp"
