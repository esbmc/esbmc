// The path on which the pointer is null continues.
fn main() {
    let x = esbmc::any_u8();
    let p = &x as *const u8;
    let q = p.wrapping_sub(p.addr());
    assert!(q.is_null());
    assert!(x != 7);
}
