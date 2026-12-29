use std::mem::MaybeUninit;

fn main() {
    let mut s = 0;
    for u in [MaybeUninit::<u8>::new(1), MaybeUninit::uninit()] {
        s = unsafe { *u.as_ptr() };
    }
    assert!(s == s);
}
