use std::sync::atomic::AtomicU32;
struct S {
    a: AtomicU32,
    b: u8,
}
static X: S = S {
    a: AtomicU32::new(1),
    b: 0,
};
fn main() {
    let p = &raw const X as *const u8;
    let v = unsafe { *p.add(4) };
    assert!(v == 0);
    assert!(X.a.as_ptr() as *const u8 == p && X.b == 0);
}
