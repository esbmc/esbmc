def copy_str(s: str) -> str:
    if not s:
        return ""
    return s[0] + copy_str(s[1:])


# "ab" is what a key-ignoring max of two str call results can return.
assert max(copy_str("ab"), copy_str("xyz"), key=len) == "ab"
