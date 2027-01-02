// esbmc#13179: `ptr::copy` requires aligned pointers even if it copies nothing.
fn main() {
    let mut a = [1u32, 2];
    let p = a.as_mut_ptr();
    let q = unsafe { p.byte_add(1) };
    unsafe { std::ptr::copy(q, p, 0) };
    assert!(a[0] == 1);
}
