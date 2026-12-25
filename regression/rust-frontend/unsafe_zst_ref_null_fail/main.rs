// A reference must be non-null even to a zero-sized value.
fn main() {
    let p: *const [u32; 0] = std::ptr::null();
    let q = &p as *const *const [u32; 0] as *const &[u32; 0];
    let r = unsafe { *q };
    let x = *r;
    assert!(x.len() == 0);
}
