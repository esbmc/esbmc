use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::new(1u32);
    let mut b = MaybeUninit::uninit();
    std::mem::swap(&mut a, &mut b);
    let x = unsafe { *a.as_ptr() };
    assert!(x == x);
}
