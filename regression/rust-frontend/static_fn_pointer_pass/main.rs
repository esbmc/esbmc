fn half(x: u8) -> u8 {
    x / 2
}
fn next(x: u8) -> u8 {
    x.wrapping_add(1)
}
static HALF: fn(u8) -> u8 = half;
static NEXT: fn(u8) -> u8 = next;
static CLOSURE: fn(u8) -> u8 = |x| x % 4;
fn main() {
    let x = esbmc::any_u8();
    let borrowed = &NEXT;
    assert!(HALF(x) <= 127);
    assert!(borrowed(x) == x.wrapping_add(1));
    assert!(CLOSURE(x) < 4);
}
