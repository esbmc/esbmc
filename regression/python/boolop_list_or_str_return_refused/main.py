def f(xs: list[str]):
    return xs or "0"


assert f(["A"]) == ["A"]
