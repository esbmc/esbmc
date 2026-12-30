fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    let mut s = Box::<[u32]>::new_uninit_slice(n);
    for i in 0..2 {
        if i < n {
            s[i].write(i as u32);
        }
    }
    assert!(unsafe { s.assume_init() }.len() == n);
}
