// A reference is never null, even to a zero-sized type.
fn main() {
    let p: *mut () = std::ptr::null_mut();
    let r = unsafe { &*p };
    assert!(*r == ());
}
