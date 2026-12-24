#[repr(transparent)]
struct W(*mut u8);
#[repr(transparent)]
struct V(W);

fn main() {
    let mut x = esbmc::any_u8();
    let old = x;
    let p: *mut u8 = &raw mut x;
    let w = unsafe { (&raw const p as *const W).read() };
    assert!(unsafe { *w.0 } == old);
    let v = unsafe { (&raw const p as *const V).read() };
    unsafe { *v.0 .0 = 7 };
    assert!(x == 7);
}
