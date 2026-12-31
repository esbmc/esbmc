fn main() {
    let a = [esbmc::any_u16(), 2, 3];
    let p = a.as_ptr();
    let n = esbmc::any_u8() as usize;
    assert!(p.wrapping_add(n).wrapping_sub(n) == p);
    // Fails for n = 1: the pointer then moved by two bytes.
    assert!(p.wrapping_add(n).addr().wrapping_sub(p.addr()) != 2);
}
