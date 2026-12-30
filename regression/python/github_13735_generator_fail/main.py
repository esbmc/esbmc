numbers = [1]
generator = (n for n in numbers)
numbers.append(5)
assert len(list(generator)) == 1
