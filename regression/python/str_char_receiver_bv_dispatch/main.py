# A character read from input() is still held as a char, not as a string.
c = input()[0]
assert c.isascii()
a = c.isalpha()
b = c.isdigit()
d = c.islower()
e = c.isspace()
f = c.upper()
g = c.lower()
