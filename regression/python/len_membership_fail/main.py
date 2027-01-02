def check(word: str) -> None:
    assert len(word) not in {2, 3}


check("ab")
