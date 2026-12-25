d = {1: 5}
e = {1: 6}
first: bool = False
chosen = (d if first else e)[1]
assert chosen != 6
