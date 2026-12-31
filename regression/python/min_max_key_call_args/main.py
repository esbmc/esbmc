def copy_str(s: str) -> str:
    if not s:
        return ""
    return s[0] + copy_str(s[1:])


def ident(s: str) -> str:
    return s


assert max(copy_str("ab"), copy_str("xyz"), key=len) == "xyz"
assert min(copy_str("ab"), copy_str("xyz"), copy_str("q"), key=len) == "q"
# A tie keeps the first argument.
assert max(copy_str("ab"), copy_str("cd"), key=len) == "ab"
# len counts code points: "é" is one, though UTF-8 spends two bytes on it.
assert max(ident("é"), ident("ab"), key=len) == "ab"
assert min(ident("ab"), ident("é"), key=len) == "é"
