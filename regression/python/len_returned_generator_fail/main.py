def count_up():
    yield 1


assert len(count_up()) == 1
