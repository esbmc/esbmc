fn main() {
    let x = esbmc::any_u8();
    let a = [1u8, x, 3];
    let b = [1u8, 5, 3];
    assert!(a < b);
}
