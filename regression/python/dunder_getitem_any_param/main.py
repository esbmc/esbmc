class A:
    def __init__(self):
        self.v = 7

    def __getitem__(self, key):
        return self.v


boxes = [A()]
x: int = boxes[0][3]
assert x == 7
