class A(Exception):

    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y


class B(Exception):

    def __init__(self, x: int, y: int):
        self.y = y
        self.x = x


class MyError(Exception):

    def __init__(self, code: int):
        self.code = code


r = 0
try:
    raise A(1, 2)
except A as e:
    r = e.x
try:
    raise B(3, 4)
except B as e:
    r = e.x
assert r == 3

code = 0
try:
    raise ValueError("v")
except ValueError as e:
    pass
try:
    raise MyError(7)
except MyError as e:
    code = e.code
assert code == 7


def f() -> int:
    try:
        raise A(1, 2)
    except A as err:
        pass
    try:
        raise B(5, 6)
    except B as err:
        return err.y
    return 0


assert f() == 6
