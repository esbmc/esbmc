# #8090: bytes.upper() gives bytes, and bytes never equal a str.
assert b"abc".upper() == "ABC"
