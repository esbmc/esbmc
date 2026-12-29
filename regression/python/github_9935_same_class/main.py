class A:
    def __init__(self):
        self.v = 1


alias = A if nondet_bool() else A
a = alias()
assert a.v == 1
