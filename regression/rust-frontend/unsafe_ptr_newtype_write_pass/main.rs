#[repr(transparent)]
struct W(*mut u8);

fn main() {
    let mut x = 5u8;
    let mut y = esbmc::any_u8();
    let old = y;
    let mut p: *mut u8 = &raw mut x;
    unsafe { (&raw mut p as *mut W).write(W(&raw mut y)) };
    assert!(unsafe { *p } == old);
    unsafe { *p = 7 };
    assert!(x == 5 && y == 7);
}
