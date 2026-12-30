# #13733: repr() of a list runs the __repr__ of its element, which raises here.
class Item:

    def __repr__(self) -> str:
        raise ValueError


item = Item()
text = repr([item])
