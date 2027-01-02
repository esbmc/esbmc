fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    let mut v: Vec<u8> = Vec::with_capacity(4);
    unsafe {
        std::ptr::write_bytes(v.as_mut_ptr(), 3, n);
        // One element more than was written.
        v.set_len(n + 1);
    }
    let x = v[n];
    assert!(x == x);
}
