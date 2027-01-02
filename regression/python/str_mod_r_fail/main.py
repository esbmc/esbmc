class S:
    def __init__(self):
        self.a = [1, 2]

    def __repr__(self):
        return "S(%r)" % (self.a,)


assert repr(S()) == "S([1, 3])"
