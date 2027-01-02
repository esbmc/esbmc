D = {"a": 1}


class Err(Exception):
    pass


def fact(n: int) -> int:
    return 1 if n <= 0 else n * fact(n - 1)
