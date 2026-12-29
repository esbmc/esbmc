fn main() {
    let a = [(1u8, ()), (2, ()), (3, ()), (4, ())];
    let p = a.as_ptr();
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let q = unsafe { p.byte_add(i) };
    assert!(unsafe { (*q).0 } == i as u8 + 1);
    assert!(unsafe { q.byte_offset_from(p) } == i as isize);
}
