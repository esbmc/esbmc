import random


class A:

    def __init__(self, flag):
        if flag:
            self.smth = self.f
        else:
            self.smth = 42

    def f(self):
        return "s"


flag = random.randint(0, 1) == 1
a = A(flag)
if flag:
    assert a.smth() == "s"
else:
    assert a.smth == 41
