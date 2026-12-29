static FLAGS: [Option<bool>; 3] = [Some(false), None, Some(true)];
fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i < 3);
    let p = &raw const FLAGS as *const u8;
    assert!(unsafe { *p.add(i) } == [0, 2, 1][i]);
    assert!(unsafe { *FLAGS.as_ptr().add(i) } == FLAGS[i]);
}
