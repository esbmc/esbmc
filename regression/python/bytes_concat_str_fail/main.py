# #8090: bytes + str raises TypeError.
assert b"ab".upper() + "C" == b"ABC"
