use std::mem::MaybeUninit;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n < 4);
    let mut buf = [MaybeUninit::<u32>::uninit(); 4];
    for i in 0..3 {
        if i < n {
            buf[i].write(i as u32);
        }
    }
    let s = unsafe { buf[..n].assume_init_ref() };
    assert!(s.len() == n);
    assert!(s.is_empty() || s[s.len() - 1] < 4);
}
