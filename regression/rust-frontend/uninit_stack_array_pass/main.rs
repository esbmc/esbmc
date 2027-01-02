use std::mem::MaybeUninit;

fn main() {
    let mut a = [MaybeUninit::<u8>::uninit(); 3];
    let n = esbmc::any_usize();
    esbmc::assume(n < 2);
    a[0].write(1);
    a[1].write(1);
    assert!(unsafe { *a[n].as_ptr() } == 1);
}
