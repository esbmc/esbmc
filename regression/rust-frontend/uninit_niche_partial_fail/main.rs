use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair {
    data: u32,
    tag: std::num::NonZeroU32,
}

fn main() {
    let mut u = MaybeUninit::<Option<Pair>>::uninit();
    unsafe { u.as_mut_ptr().cast::<u32>().write(0) };
    let none = unsafe { (*u.as_ptr()).is_none() };
    let _n = none;
}
