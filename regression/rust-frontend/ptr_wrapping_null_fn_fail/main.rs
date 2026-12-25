// Core calls the method here, and the null path continues all the same.
fn main() {
    let x = esbmc::any_u8();
    let p = &x as *const u8;
    let q = [p.addr()].into_iter().fold(p, <*const u8>::wrapping_sub);
    assert!(q.is_null());
    assert!(x != 7);
}
