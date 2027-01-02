use std::mem::MaybeUninit;

fn main() {
    let a = [MaybeUninit::<()>::uninit(); 3];
    let n = esbmc::any_usize();
    esbmc::assume(n < 3);
    unsafe { *a[n].as_ptr() };
    assert!(n < 3);
    let b: [MaybeUninit<u8>; 0] = [MaybeUninit::uninit(); 0];
    assert!(b.len() == 0);
}
