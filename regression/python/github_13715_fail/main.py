# #13715: the finally's assert is reached when the except handler raises.
def load() -> None:
    try:
        raise ValueError
    except ValueError:
        raise KeyError
    finally:
        assert False


try:
    load()
except KeyError:
    pass
