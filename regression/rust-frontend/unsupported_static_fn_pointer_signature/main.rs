fn identity(x: i8) -> i8 {
    x
}
static F: fn(u8) -> u8 = unsafe { std::mem::transmute(identity as fn(i8) -> i8) };
fn main() {
    assert!(F(200) == 200);
}
