use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut a = MaybeUninit::<bool>::uninit();
    unsafe { *(a.as_mut_ptr() as *mut u8) = x };
    let b = a;
    let y = unsafe { *(b.as_ptr() as *const u8) };
    assert!(y == x);
}
