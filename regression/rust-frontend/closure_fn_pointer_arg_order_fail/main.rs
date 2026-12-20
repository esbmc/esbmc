fn main() {
    let sub: fn(u8, u8) -> u8 = |a, b| a - b;
    assert!(sub(3, 1) == 1);
}
