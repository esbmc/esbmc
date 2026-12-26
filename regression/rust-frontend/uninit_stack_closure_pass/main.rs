use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u32>::new(8);
    let f = move || unsafe { *u.as_ptr() };
    assert!(f() == 8);
}
