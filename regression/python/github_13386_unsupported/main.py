# #13386: a bytes rebound to an int in a branch has no one type after it, so
# the rebinding is refused.
def first(c: bool) -> int:
    b = b"abc"
    x = b[0]
    if c:
        b = 5
    return x


assert first(True) == 97
