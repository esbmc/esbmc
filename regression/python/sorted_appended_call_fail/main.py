def positions(text: str) -> None:
    found = [5]
    found.append(text.find("b"))
    assert sorted(found) == [0, 5]


positions("ab")
