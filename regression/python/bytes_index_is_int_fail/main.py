# #8090: an item of bytes is an int, which never equals a str.
assert b"abc".upper()[0] == "A"
