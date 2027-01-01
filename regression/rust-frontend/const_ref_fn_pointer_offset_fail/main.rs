fn half(x: u8) -> u8 {
    x / 2
}
fn next(x: u8) -> u8 {
    x.wrapping_add(1)
}
const PAIR: &[fn(u8) -> u8; 2] = &[half, next];
const SECOND: &fn(u8) -> u8 = &PAIR[1];
fn main() {
    let x = esbmc::any_u8();
    assert!(SECOND(x) == x / 2);
}
