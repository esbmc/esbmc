fn main() {
    let p: *const u8 = std::ptr::null();
    assert!(!p.is_null());
}
