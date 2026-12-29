# list() of a bytes parameter and of a bytes literal is the list of its
# integer elements (#11172).
def f(d: bytes) -> int:
    l = list(d)
    return len(l) * 1000 + l[0] + l[2]


assert f(b"abc") == 3000 + 97 + 99
x = list(b"ab")
assert x == [97, 98]
