# #13386: a bytes rebound to an int keeps the values read before, and the int
# is what the name reads after.
b = b"abc"
x = b[0]
b = 5
assert x == 97
assert b == 6
