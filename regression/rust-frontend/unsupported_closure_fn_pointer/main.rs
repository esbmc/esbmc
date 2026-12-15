fn main() {
    let f: fn(u8) -> u8 = |x| x + 1;
    assert!(f(1) == 2);
}
