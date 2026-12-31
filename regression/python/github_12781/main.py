# An operator on a parameter holding an instance calls its class's dunder,
# so the function returns what that dunder returns (#12781).
class A:

    def __add__(self, o):
        return 5

    def __sub__(self, o) -> int:
        return 7

    def __mul__(self, o):
        return "m"


def add(x):
    return x + 1


def sub(x):
    y = x - 1
    return y


def mul(x):
    return x * 2.5


assert add(A()) == 5
assert sub(A()) == 7
assert mul(A()) == "m"
