use std::mem::MaybeUninit;

fn main() {
    let mut v: Vec<MaybeUninit<u8>> = Vec::with_capacity(1);
    v.push(MaybeUninit::uninit());
    let x = unsafe { *v[0].as_ptr() };
    assert!(x == x);
}
