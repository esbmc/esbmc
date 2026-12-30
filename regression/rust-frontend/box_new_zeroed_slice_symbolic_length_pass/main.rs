fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= 1 << 20);
    let b = Box::<[u8]>::new_zeroed_slice(n);
    let b = unsafe { b.assume_init() };
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    assert!(b[i] == 0);
}
