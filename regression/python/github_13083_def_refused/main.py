# #13083: a call by the name that a def in an `if` binds may run the builtin.
FLAG = True
if FLAG:

    def abs(v: int) -> int:
        return 7


assert abs(-3) == 3
