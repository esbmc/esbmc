# list(bytes) is a list of ints in CPython (list(b"ab") == [97, 98]). A bytes
# value held in a variable with no bytes annotation is not lowered to the
# element-wise comprehension, so it must be rejected with a clean error rather
# than silently reusing the list(str) char-string lowering (a wrong verdict).
b = b"ab"
x = list(b)
