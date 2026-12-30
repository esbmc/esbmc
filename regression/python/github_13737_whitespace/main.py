def words(text: str) -> int:
    return len(text.split())


def trimmed(text: str) -> str:
    return text.strip()


assert "a\u00a0b".split() == ["a", "b"]
assert "\u00a0x\u2009".strip() == "x" and "x\u0085".rstrip() == "x"
assert "\u00a0".isspace() and not "\u00e9".isspace()
assert b" \x80".rstrip() == b" \x80"

assert words("a\u00a0b\u3000") == 2 and words("\u00e9") == 1
assert trimmed("\u2003x\u00a0") == "x"
