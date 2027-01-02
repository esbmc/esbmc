// The padding of `s` can be reached from `p`.
fn f(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    x
}
fn main() {
    let s = (1u8, 2u32);
    let p = &raw const s.0;
    assert!(unsafe { *p } == 1);
    assert!(f(s.1) == 2);
}
