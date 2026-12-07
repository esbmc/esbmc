def main() -> None:
    arr = nondet_list(nondet_int)
    if len(arr) != 3:
        return
    if arr[1] < 0:
        assert arr.count(arr[1]) >= 1
        assert arr.index(arr[1]) <= 1
        assert arr[1] in {arr[1]: 1}
        assert arr[1] in {arr[1], 5}
        arr.remove(arr[1])
        assert len(arr) == 2


main()
