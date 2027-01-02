class A(Exception):

    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y


class B(Exception):

    def __init__(self, x: int, y: int):
        self.y = y
        self.x = x


r = 0
try:
    raise A(1, 2)
except A as e:
    r = e.x
try:
    raise B(3, 4)
except B as e:
    r = e.x
assert r == 4
