fn main() {
    let x = 5u8;
    let p = &x as *const u8;
    assert!(!p.wrapping_sub(p.addr()).is_null());
}
