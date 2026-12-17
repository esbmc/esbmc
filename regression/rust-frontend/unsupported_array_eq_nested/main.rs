fn main() {
    let x = esbmc::any_u8();
    let a = [[1u8, x], [3, 4]];
    assert!((a == [[1, 2], [3, 4]]) == (x == 2));
}
