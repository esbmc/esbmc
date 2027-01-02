// Reading through a reference needs it to be non-null, even for a `()`.
fn main() {
    let p: *const () = std::ptr::null();
    let q = &p as *const *const () as *const &();
    let r = unsafe { *q };
    let x = *r;
    assert!(x == ());
}
