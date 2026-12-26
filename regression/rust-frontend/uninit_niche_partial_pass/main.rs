use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair {
    tag: std::num::NonZeroU32,
    data: u32,
}

fn main() {
    let mut u = MaybeUninit::<Option<Pair>>::uninit();
    unsafe { u.as_mut_ptr().cast::<u32>().write(0) };
    let e = unsafe { *u.as_ptr() };
    assert!(e.is_none());
}
