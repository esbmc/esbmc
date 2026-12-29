# #12543: a wrong assertion on an exception's int argument is caught.
e = Exception(1)
assert e.args[0] == 2
