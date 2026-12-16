fn main() {
    let n = esbmc::any_u8() as usize;
    let a = [esbmc::any_u16(), 2, 3, 4];
    let p = a.as_ptr();
    // The step is the element size, past the end of the array too.
    assert!(p.wrapping_add(n).addr().wrapping_sub(p.addr()) == n * 2);
    assert!(p.wrapping_sub(n).addr().wrapping_add(n * 2) == p.addr());
    assert!(p.wrapping_add(n).wrapping_sub(n) == p);
    // Adding usize::MAX is a step back by one element, and 1 undoes it.
    assert!(p.wrapping_add(usize::MAX).wrapping_add(1) == p);
    assert!(p.wrapping_sub(usize::MAX) == p.wrapping_add(1));
    let q = p.wrapping_offset(-3).wrapping_offset(3);
    assert!(q == p);
}
