static mut LAST: *const u8 = std::ptr::null();
fn main() {
    let x = esbmc::any_u8();
    if x > 3 {
        unsafe { LAST = &x };
    }
    assert!(unsafe { *LAST } == x);
}
