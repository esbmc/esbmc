use std::mem::MaybeUninit;

fn main() {
    let b = Box::new(MaybeUninit::<u32>::uninit());
    let x = unsafe { *b.as_ptr() };
    assert!(x == x);
}
