try:
    divmod(None, 2)
    assert False
except TypeError:
    pass
