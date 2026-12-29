use std::mem::MaybeUninit;

#[repr(C)]
struct Pair {
    a: u16,
    b: u16,
}

fn main() {
    let mut u = MaybeUninit::<Pair>::uninit();
    unsafe { u.as_mut_ptr().cast::<u16>().write(1) };
    let p = unsafe { u.assume_init() };
    assert!(p.a == 1);
    let _b = p.b;
}
