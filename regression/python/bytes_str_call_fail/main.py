# #8090: str() of bytes is its repr, never the text of the bytes.
assert str(b"x") == "x"
