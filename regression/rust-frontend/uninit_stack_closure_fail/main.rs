use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u32>::uninit();
    let f = move || unsafe { *u.as_ptr() };
    let x = f();
    assert!(x == x);
}
