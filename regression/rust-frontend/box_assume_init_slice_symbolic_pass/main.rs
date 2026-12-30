fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    let mut s = Box::<[u32]>::new_uninit_slice(n);
    for i in 0..3 {
        if i < n {
            s[i].write(i as u32);
        }
    }
    let s = unsafe { s.assume_init() };
    assert!(s.len() == n);
    assert!(n == 0 || s[n - 1] as usize == n - 1);
}
