# An operand is read before a later operand's walrus binds it (#12982).
n = 1
x = n + (n := 5)
assert x == 6
assert n == 5
