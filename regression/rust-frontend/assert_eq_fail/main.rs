fn main() {
    let a = esbmc::any_u8();
    let arr = [a, 3];
    assert_eq!(arr[0], arr[1] + 2);
}
