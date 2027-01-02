# #13124: repeating a list display reads its elements as the display ran.
n = 1
xs = [n, (n := 5)] * 2
assert xs[0] == 5
