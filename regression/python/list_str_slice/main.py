assert list("ab"[::-1]) == ["b", "a"]
assert list("abc"[1:]) == ["b", "c"]
s = "abcd"
t = s[1:3]
assert list(t) == ["b", "c"]
assert len(list(s[::2])) == 2
assert [c for c in "abc"[:2]] == ["a", "b"]
n = 0
for c in s[2:]:
    n += 1
assert n == 2
