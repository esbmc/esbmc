use std::mem::MaybeUninit;

fn main() {
    let slot = MaybeUninit::new(Box::new(3u8));
    let a = unsafe { slot.assume_init_read() };
    let b = unsafe { slot.assume_init_read() };
    assert!(*a == 3);
    drop(a);
    drop(b);
}
