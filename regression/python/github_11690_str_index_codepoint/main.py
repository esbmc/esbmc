def at(t: str, i: int) -> str:
    return t[i]


s = "aéb"
assert s[1] == "é"
assert s[2] == "b"
assert s[-1] == "b"
assert s[-2] == "é"
assert len(s[1]) == 1

n = 0
for c in s:
    if c == "é":
        n += 1
assert n == 1

assert at(s, 1) == "é"
assert at("x€y", -1) == "y"

try:
    s[3]
    assert False
except IndexError:
    pass
