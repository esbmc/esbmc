fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize);
    let mut b = Box::<[u8]>::new_zeroed_slice(n);
    b[n - 1].write(1);
    let b = unsafe { b.assume_init() };
    let i = esbmc::any_usize();
    esbmc::assume(i < n);
    assert!(b[i] == 0);
}
