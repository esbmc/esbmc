def split(text: str) -> list:
    return list(text)


letters = list('éa€')
assert len(letters) == 3 and letters[0] == 'é' and letters[2] == '€'

word = 'a😀'
chars = list(word)
assert len(chars) == 2 and chars[1] == '😀'
assert len(split('éa')) == 2

pair = tuple('éa')
assert len(pair) == 2 and pair[1] == 'a'

back = list(reversed(word))
assert back[0] == '😀' and back[1] == 'a'

grown = ['x']
grown.extend('éa')
assert len(grown) == 3 and grown[1] == 'é'

first, second = 'éa'
assert first == 'é' and second == 'a'

assert len(set('éaé')) == 2
assert '-'.join('éa') == 'é-a'
