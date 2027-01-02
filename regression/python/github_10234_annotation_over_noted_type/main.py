# #10234: the parameter's annotation types the list, not the int list a tuple
# literal of the same shape holds.
a = ([1, 2], 3.0)

def g(n: int) -> list[float]:
    return [1.5, 2.5]

def f(t: tuple[list[float], float]) -> float:
    x, y = t[0]
    return x + y

assert f((g(0), 1.0)) == 4.0
