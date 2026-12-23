# An indexed character is a str: it never equals its character code.
s = "abc"
c = s[0]
x = 97.0
assert c != x
