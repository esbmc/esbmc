// esbmc#13179: the destination of an empty copy must be aligned too.
fn main() {
    let a = [1u32, 2];
    let mut b = [3u32, 4];
    let q = unsafe { b.as_mut_ptr().byte_add(2) };
    unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), q, 0) };
    assert!(b[0] == 3);
}
