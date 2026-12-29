class B:
    def set(self):
        self.h = self.f

    def f(self):
        return 1


class A(B):
    def f(self):
        return 2


class C(B):
    def f(self):
        return "c"


a = A()
a.set()
assert a.h() == 2
c = C()
c.set()
r = c.h()
assert r == "c"
