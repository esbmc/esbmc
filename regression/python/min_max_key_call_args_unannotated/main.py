def lcs(a, b):
    if not a or not b:
        return ''
    elif a[0] == b[0]:
        return a[0] + lcs(a[1:], b[1:])
    else:
        return max(lcs(a, b[1:]), lcs(a[1:], b), key=len)


r = lcs("ab", "b")
assert r == "b"
assert lcs("ab", "ba") == "a"
