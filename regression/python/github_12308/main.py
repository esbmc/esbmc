# Issue 12308: v in (1, 2) over the values of a dict held in an attribute.
class C:
    def __init__(self):
        self.opts = {"a": 1, "b": 2}


c = C()
for k, v in c.opts.items():
    assert v in (1, 2)
