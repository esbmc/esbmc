fn main() {
    let i = esbmc::any_usize();
    let b: Box<[u8]> = Box::new([4, 5]);
    let p = &raw const b[0];
    esbmc::assume(i <= 2 && unsafe { *p } == 4);
    assert!(b[i] >= 4);
}
