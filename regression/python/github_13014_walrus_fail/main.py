# An argument keeps the bytes read before a walrus binds a longer one (#13014).
def first(a: bytes, b: bytes) -> int:
    return a[0]


s = b"ab"
assert first(s, (s := b"yzw")) == 121
