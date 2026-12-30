use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let (mut a, mut b) = (MaybeUninit::new(true), MaybeUninit::new(false));
    unsafe { *(a.as_mut_ptr() as *mut u8) = x };
    std::mem::swap(&mut a, &mut b);
    assert!(unsafe { *(b.as_ptr() as *const u8) } == x);

    let (mut c, mut d) = (true, false);
    unsafe { *(&raw mut c as *mut u8) = x };
    unsafe { std::ptr::swap(&raw mut c, &raw mut d) };
    assert!(!c && unsafe { *(&raw const d as *const u8) } == x);
}
