def last(text: str, part: str) -> int:
    return text.rfind(part, 0, 3)


assert last('ééa', 'a') == -1
