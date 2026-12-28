# A list display is a default value of the function under --function (#12911).
def f(a: list[int] = [1, 2]) -> int:
    return 1


assert f() == 1
