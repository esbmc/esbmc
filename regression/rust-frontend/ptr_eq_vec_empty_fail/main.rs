// Without a buffer, both pointers are the same dangling address.
fn main() {
    let (a, b): (Vec<u8>, Vec<u8>) = (Vec::new(), Vec::new());
    assert!(a.as_ptr() != b.as_ptr());
}
