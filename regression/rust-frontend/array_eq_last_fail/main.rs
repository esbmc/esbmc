fn main() {
    let x = esbmc::any_u16();
    let a = [4u16, 5, 6, x];
    let b = [4u16, 5, 6, 7];
    assert!(a == b);
}
