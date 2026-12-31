# A list element is read before a later element's walrus binds it (#12911).
n = 1
assert [n, (n := 5)] == [5, 5]
