// Subtracting a pointer's own address gives null, and no other step does.
fn main() {
    let x = esbmc::any_u8();
    let p = &x as *const u8;
    let n = esbmc::any_usize();
    let q = p.wrapping_sub(n);
    assert!(q.is_null() == (n == p.addr()));
    assert!(q.addr() == p.addr().wrapping_sub(n));
    // The way back leads to the same object.
    assert!(q.wrapping_add(n) == p);
    assert!(unsafe { *q.wrapping_add(n) } == x);
    let a = [1u32, 2];
    let r = a.as_ptr();
    assert!(r.wrapping_sub(r.addr() / 4).is_null());
    assert!(r.wrapping_byte_add(r.addr().wrapping_neg()).is_null());
}
