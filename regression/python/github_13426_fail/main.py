# #13426: the attribute holds the slice, not the start of the source bytes.
class K:

    def __init__(self) -> None:
        self.b = b"abcde"[1:3]


k = K()
assert k.b[0] == 97
