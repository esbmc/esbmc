def positions(text: str) -> None:
    found = [5]
    found.append(text.find("b"))
    found.append(len(text))
    assert sorted(found) == [1, 2, 5]
    assert sorted(found, reverse=True) == [5, 2, 1]


positions("ab")
