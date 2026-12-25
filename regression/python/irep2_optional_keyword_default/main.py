# A default is wrapped when a keyword argument skips an Optional parameter.
import picker

p = picker.Picker()
assert p.pick(y=2) == 9
assert p.pick(None, y=2) == 2
