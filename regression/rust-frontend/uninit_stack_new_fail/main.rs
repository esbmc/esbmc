use std::mem::MaybeUninit;

fn main() {
    let a = MaybeUninit::new([MaybeUninit::<u8>::uninit(); 2]);
    let x = unsafe { *(*a.as_ptr())[0].as_ptr() };
    assert!(x == x);
}
