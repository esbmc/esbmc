# A walrus binding an int retypes the float the left operand reads (#12982).
x = 2.5
r = x + (x := 1)
assert r == 3.5
