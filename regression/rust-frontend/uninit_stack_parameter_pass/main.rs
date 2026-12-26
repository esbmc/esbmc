use std::mem::MaybeUninit;

fn f(mut x: u32, u: &MaybeUninit<u32>, spoil: bool) -> u32 {
    let p = &raw mut x;
    if spoil {
        unsafe { std::ptr::copy_nonoverlapping(u.as_ptr(), p, 1) };
        return 0;
    }
    x
}
fn main() {
    let u = MaybeUninit::uninit();
    let b = f(1, &u, true);
    assert!(b == 0 && f(2, &u, false) == 2);
}
