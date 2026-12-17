def copy_str(s: str) -> str:
    if not s:
        return ""
    return s[0] + copy_str(s[1:])


s = "é!"
t = s[1:]
assert t == "!"
assert s[:1] == "é"
assert s[::-1] == "!é"
assert copy_str("é") == "é"
