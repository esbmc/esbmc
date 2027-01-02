use std::mem::MaybeUninit;

fn main() {
    let mut v: Vec<MaybeUninit<u8>> = Vec::with_capacity(1);
    v.push(MaybeUninit::uninit());
    v[0].write(9);
    assert!(unsafe { *v[0].as_ptr() } == 9);
}
