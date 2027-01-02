# The reads and int stores of a global in other scopes are not known here.
total = 0


def add(amount: float) -> None:
    global total
    total += amount


add(0.5)
assert total == 0.5
