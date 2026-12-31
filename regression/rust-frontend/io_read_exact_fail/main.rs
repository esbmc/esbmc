use std::io::Read;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut input: &[u8] = &[1, 2, 3][..n];
    let mut buffer = [0u8; 2];
    assert!(input.read_exact(&mut buffer).is_ok());
}
