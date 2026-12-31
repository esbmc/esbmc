# g() runs the builtin above the import and the def below it (#12900).
def g(v: int) -> int:
    return abs(v)


assert g(-3) == 3
from lib import abs

assert g(-3) == 7
