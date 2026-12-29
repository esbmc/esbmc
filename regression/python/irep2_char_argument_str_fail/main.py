# An indexed character passed as a str argument is a one-character str.
def size(t: str) -> int:
    return len(t)


s = "abc"
c = s[1]
n = size(c)
assert n != 1
