# #13733: repr() of a list held in a name does not run the __repr__ of its
# elements yet: the list does not keep their classes.
class Item:

    def __repr__(self) -> str:
        raise ValueError


items = [Item()]
text = repr(items)
