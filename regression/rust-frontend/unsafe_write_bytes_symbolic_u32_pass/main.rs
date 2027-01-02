fn main() {
    let mut a = [7u32; 8];
    let k = esbmc::any_usize();
    let c = esbmc::any_usize();
    esbmc::assume(k <= 8 && c <= 8 - k);
    let b = esbmc::any_u8();
    unsafe { a.as_mut_ptr().add(k).write_bytes(b, c) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 8);
    if i >= k && i < k + c {
        assert!(a[i] == u32::from_ne_bytes([b; 4]));
    } else {
        assert!(a[i] == 7);
    }
}
