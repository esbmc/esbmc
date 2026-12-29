fn main() {
    let a = [esbmc::any_u32(), 2];
    let p = a.as_ptr();
    // Wrong by a factor of four: the pointee is a u32.
    assert!(p.wrapping_add(1).addr().wrapping_sub(p.addr()) == 1);
}
