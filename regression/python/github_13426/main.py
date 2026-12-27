# #13426: a bytes slice stored in an attribute by a constructor outlives it.
class K:

    def __init__(self) -> None:
        self.b = b"abcde"[1:3]
        x = b"xyz"[0:2]
        self.c = x


k = K()
j = K()
assert k.b[0] == 98
assert k.b[1] == 99
assert j.c[1] == 121
