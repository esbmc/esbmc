static mut LAST: *const u8 = std::ptr::null();
fn remember(value: &u8) {
    unsafe { LAST = value };
}
fn main() {
    let x = esbmc::any_u8();
    if esbmc::any_bool() {
        remember(&x);
    }
    assert!(unsafe { !LAST.is_null() });
}
