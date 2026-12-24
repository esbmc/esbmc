// A [u8; 8] need not be aligned for a u64 (esbmc#13032).
fn main() {
    let a: [u8; 8] = [1; 8];
    let p = &raw const a as *const u64;
    assert!(unsafe { *p } == 0x0101010101010101);
}
