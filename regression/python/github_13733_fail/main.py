# #13733: an f-string runs __str__, which raises here.
class Item:

    def __str__(self) -> str:
        raise ValueError


item = Item()
text = f"{item}"
