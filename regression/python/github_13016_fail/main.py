class H:

    def __init__(self, v: bytes) -> None:
        self.v = v


h = H(b"abc")
assert h.v[0] == 97
assert h.v[1] == 97
