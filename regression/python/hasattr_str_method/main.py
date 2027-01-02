def has_upper(s: str) -> bool:
    return hasattr(s, "upper")


word = "ab"
assert hasattr(word, "upper") and hasattr("x", "zfill")
assert not hasattr(word, "append")
assert has_upper(word)
