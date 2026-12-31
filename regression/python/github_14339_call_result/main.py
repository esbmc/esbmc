import random


class A:
    def __init__(self, flag):
        if flag:
            self.smth = self.func2
        else:
            self.smth = self.func3()

    def func2(self):
        return "Hello from func2"

    def func3(self):
        return 42


flag = random.randint(0, 1) == 1
a = A(flag)
if flag:
    assert a.smth() == "Hello from func2"
else:
    assert a.smth == 42
