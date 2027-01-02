class S:
    def __init__(self):
        self.a = [1, 2]

    def __repr__(self):
        return "S(%r)" % (self.a,)


assert repr(S()) == "S([1, 2])"
assert "%r and %r" % ("a", 5) == "'a' and 5"
assert "%r" % True == "True"
