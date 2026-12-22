// Writing through a reference needs it to be non-null, even for a `()`.
fn main() {
    let p: *mut () = std::ptr::null_mut();
    let q = &p as *const *mut () as *const &mut ();
    let r = unsafe { q.read() };
    *r = ();
}
