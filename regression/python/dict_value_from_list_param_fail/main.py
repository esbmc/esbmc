# A dict read out of a list parameter used to have its value read as a str,
# so an int value compared unequal to what it holds.
def f(data):
    return data[1]["c"]


assert f([{"c": 2}, {"c": 1}]) == 2
