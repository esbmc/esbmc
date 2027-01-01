extern "C" fn identity(x: u8) -> u8 {
    x
}
static F: fn(u8) -> u8 = unsafe { std::mem::transmute(identity as extern "C" fn(u8) -> u8) };
fn main() {
    assert!(F(7) == 7);
}
