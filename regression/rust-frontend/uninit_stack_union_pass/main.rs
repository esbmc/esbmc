use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
union U {
    a: u32,
    b: [u8; 4],
}
fn main() {
    let u = MaybeUninit::<U>::uninit();
    let mut v = unsafe { u.as_ptr().read() };
    v.b = [1, 0, 0, 0];
    assert!(unsafe { v.a } == 1);
}
