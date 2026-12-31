def normalize(x):
    first = ""
    second = [""]
    third = 0
    fourth = ""

    i = 0

    while i < 4:
        if i == 0:
            if isinstance(x, int):
                first = str(x)

        elif i == 1:
            if isinstance(first, str):
                second = [first]

        elif i == 2:
            if isinstance(second, list):
                third = len(second)

        else:
            if isinstance(third, int):
                fourth = str(third)

        i += 1

    strings = []
    numbers = []
    lists = []

    strings.append(first)
    strings.append(fourth)
    numbers.append(third)
    lists.append(second)

    text = strings[0] + strings[1]
    number = numbers[0] + 10
    nested = lists[0][0] + strings[1]

    assert text == "51"
    assert number == 11
    assert nested == "51"

    return nested


value = normalize(5)
assert value == "51"
