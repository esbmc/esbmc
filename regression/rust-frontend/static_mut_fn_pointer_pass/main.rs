fn half(x: u8) -> u8 {
    x / 2
}
fn next(x: u8) -> u8 {
    x.wrapping_add(1)
}
static mut HANDLER: fn(u8) -> u8 = half;
fn install(choice: bool) {
    if choice {
        unsafe { HANDLER = next };
    }
}
fn main() {
    let x = esbmc::any_u8();
    let choice = esbmc::any_bool();
    let before = unsafe { HANDLER(x) };
    assert!(before == x / 2);
    install(choice);
    let after = unsafe { HANDLER(x) };
    assert!(after == if choice { x.wrapping_add(1) } else { x / 2 });
}
