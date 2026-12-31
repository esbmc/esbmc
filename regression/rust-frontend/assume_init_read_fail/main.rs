use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<[u8; 4]>::uninit();
    let v = unsafe { u.assume_init_read() };
    let _v = v;
}
