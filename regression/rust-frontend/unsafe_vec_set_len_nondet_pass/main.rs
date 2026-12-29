fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut v: Vec<u8> = Vec::with_capacity(3);
    unsafe {
        v.set_len(n);
    }
    assert!(v.len() <= 3);
}
