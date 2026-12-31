fn id(x: u8) -> u8 {
    x
}
fn main() {
    let x = esbmc::any_u8();
    let a = (id, x);
    let p = &raw const a as *const u8;
    assert!(unsafe { *p } == x);
    assert!(a.0(3) == 3);
}
