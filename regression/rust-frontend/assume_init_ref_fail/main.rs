use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u32>::uninit();
    let r = unsafe { u.assume_init_ref() };
    let x = *r;
    let _x = x;
}
