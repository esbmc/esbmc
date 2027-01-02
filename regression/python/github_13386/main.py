# #13386: a bytes rebound to another type keeps the values read before.
def local() -> int:
    b = b"abc"
    x = b[0]
    b = 5
    return x + b


b = b"abc"
x = b[0]
b = 5
assert x == 97 and b == 5
assert local() == 102
c = b"xyz"
n = c[2]
c = "s"
assert n == 122 and c == "s"
