// A [u8; 16] is aligned to 1, not to its size (esbmc#13032).
fn main() {
    let a: [u8; 16] = [1; 16];
    assert!((&raw const a) as usize % 16 == 0);
}
