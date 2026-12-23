s = "\x1c"
assert s.isspace()
assert "\x1fa\x1c".strip() == "a"
assert "\x1ca".lstrip() == "a"
assert "a\x1e".rstrip() == "a"
assert len("a\x1db".split()) == 2
assert len("a\vb\fc\x1cd".splitlines()) == 4
assert len("a\x1fb".splitlines()) == 1
for c in "\x1d":
    assert c.isspace()

assert not b"\x1c".isspace()
assert b"\x1ca\x1c".strip() == b"\x1ca\x1c"
assert len(b"a\x1cb".split()) == 1
assert len(b"a\vb".splitlines()) == 1


def f(s: str, t: str, u: str) -> None:
    assert s.isspace()
    assert t.strip() == "a"
    assert len(u.split()) == 2


def h(b: bytes, c: bytes) -> None:
    assert not b.isspace()
    assert c.strip() == c


f("\x1c", "\x1fa\x1c", "a\x1db")
h(b"\x1c", b"\x1fa\x1c")
