# The closure would keep reading the int.
def f() -> float:
    n = 5

    def current() -> float:
        return n

    n /= 2
    return current()


assert f() == 2.5
