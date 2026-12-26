def f(a: str, n: int) -> str:
    try:
        raise ValueError(a, n)
    except ValueError as e:
        return str(e)


assert f("a", 5) != "('a', 5)"
