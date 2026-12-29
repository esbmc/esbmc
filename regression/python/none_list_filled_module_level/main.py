class Box:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


n = 3
boxes = [None] * n
for k in range(n):
    boxes[k] = Box(k * 2)
assert boxes[2].get() == 4
assert len(boxes) == 3
