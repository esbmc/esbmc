# A lookup in a conditional expression leaves no place to copy the str (#12773).
s = "ab"


def t() -> int:
    global s
    s = "yz"
    return 1


def same(a: str, b: int) -> bool:
    return a == "ab"


checks = {"same": same}
makers = {"t": t}
i = 0
x = 1 if 0 <= i <= checks["same"](s, makers["t"]() + 0) else 2
