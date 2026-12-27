# #13083: a call by the name that an import in an `if` binds may run the builtin.
FLAG = True
if FLAG:
    from lib import abs_ as abs

assert abs(-3) == 3
