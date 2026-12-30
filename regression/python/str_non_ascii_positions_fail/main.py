def where(text: str, part: str) -> int:
    return text.find(part)


assert where('éa', 'a') == 2
