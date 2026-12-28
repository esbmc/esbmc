# #8090: a slice of bytes is bytes, which never equal a str.
x = b"abc"
assert x.upper()[0:2] == "AB"
