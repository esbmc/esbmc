fn main() {
    let p: *const () = core::ptr::null();
    assert!(p.is_null());
}
