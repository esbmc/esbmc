# A lookup in an arm of a conditional expression leaves no place to copy the
# bytes (#12774).
b = b"abc"


def t() -> int:
    global b
    b = b"xyz"
    return 1


def f(x: bytes, k: int) -> int:
    return x[0] + k


ops = {"f": f}
makers = {"t": t}
i = 0
x = 2 if i else 0 <= i <= ops["f"](b, makers["t"]() + 0)
