fn half(x: u8) -> u8 {
    x / 2
}
fn next(x: u8) -> u8 {
    x.wrapping_add(1)
}
const TABLE: [&fn(u8) -> u8; 2] = [&(half as fn(u8) -> u8), &(next as fn(u8) -> u8)];
const PAIR: &[fn(u8) -> u8; 2] = &[half, next];
const SECOND: &fn(u8) -> u8 = &PAIR[1];
fn main() {
    let x = esbmc::any_u8();
    let second = esbmc::any_bool();
    let result = TABLE[second as usize](x);
    assert!(result == if second { x.wrapping_add(1) } else { x / 2 });
    assert!(SECOND(x) == x.wrapping_add(1));
}
