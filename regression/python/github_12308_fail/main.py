class C:
    def __init__(self):
        self.opts = {"a": 1, "b": 2}


c = C()
for k, v in c.opts.items():
    assert v not in (1, 2)
