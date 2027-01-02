fn main() {
    let a = [1u32, 2, 3];
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= 3 && j <= 3);
    let p = a.as_ptr();
    let q = p.wrapping_add(i);
    let r = p.wrapping_add(j);
    assert!(unsafe { q.offset_from(r) } == i as isize - j as isize);
    // Pointers to one address need not point into an allocation.
    let far = p.wrapping_add(100);
    assert!(unsafe { far.offset_from(far) } == 0);
    let address = 8usize as *const u32;
    assert!(unsafe { address.offset_from(address) } == 0);
    // Neither do the operands of a comparison. The address of `far` may wrap.
    assert!(far != p && (far > p || far < p));
}
