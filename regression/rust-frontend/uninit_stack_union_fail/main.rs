use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
union U {
    a: u32,
    b: [u8; 4],
}
fn main() {
    let u = MaybeUninit::<U>::uninit();
    let v = unsafe { u.as_ptr().read() };
    let x = unsafe { v.a };
    assert!(x == x);
}
