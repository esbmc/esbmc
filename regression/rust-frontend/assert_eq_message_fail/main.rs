fn main() {
    let a = esbmc::any_u8();
    let b = a / 2;
    assert!(b <= a, "b = {b}");
    assert_eq!(b * 2, a, "a = {} is odd", a);
}
