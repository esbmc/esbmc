fn main() {
    let a = [(7u8, ()), (8, ()), (9, ()), (10, ())];
    let p = &raw const a as *const u8;
    let i = esbmc::any_usize();
    esbmc::assume(i < 4);
    let q = unsafe { p.add(i) };
    assert!(unsafe { *q } == 7 + i as u8);
}
