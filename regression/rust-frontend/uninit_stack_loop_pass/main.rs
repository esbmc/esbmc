use std::mem::MaybeUninit;

fn main() {
    let mut a = [const { MaybeUninit::<u16>::uninit() }; 3];
    let mut i = 0;
    while i < 3 {
        a[i] = MaybeUninit::new(i as u16);
        i += 1;
    }
    let n = esbmc::any_usize();
    esbmc::assume(n < 3);
    assert!(unsafe { *a[n].as_ptr() } == n as u16);
}
