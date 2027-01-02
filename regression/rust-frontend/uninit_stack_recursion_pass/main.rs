use std::mem::MaybeUninit;

fn f(n: u32) -> u32 {
    let mut u = MaybeUninit::<u32>::uninit();
    if n > 0 {
        let r = f(n - 1);
        u.write(r + 1);
    } else {
        u = MaybeUninit::new(0);
    }
    unsafe { *u.as_ptr() }
}
fn main() {
    assert!(f(2) == 2);
}
