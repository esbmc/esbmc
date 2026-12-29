def f() -> int:

    class A:
        x = 1

    a = A()
    return a.x


assert f() == 1
