// ptr::read needs an aligned pointer, which a [u8; 8] does not give (esbmc#13032).
fn main() {
    let a: [u8; 8] = [1; 8];
    let p = &raw const a as *const u64;
    assert!(unsafe { p.read() } == 0x0101010101010101);
}
