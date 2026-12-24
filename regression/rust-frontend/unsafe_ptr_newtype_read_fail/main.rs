#[repr(transparent)]
struct W(*mut u8);

fn main() {
    let mut x = esbmc::any_u8();
    let p: *mut u8 = &raw mut x;
    let w = unsafe { (&raw const p as *const W).read() };
    assert!(unsafe { *w.0 } != 5);
}
