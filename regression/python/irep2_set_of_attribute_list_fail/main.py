class Bag:
    def __init__(self):
        self.items = [1, 2, 1]


bag = Bag()
assert len(set(bag.items)) == 3
