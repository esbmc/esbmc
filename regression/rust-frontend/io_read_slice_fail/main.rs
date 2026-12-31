use std::io::Read;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut input: &[u8] = &[1, 2, 3][..n];
    let mut buffer = [0u8; 2];
    let read = input.read(&mut buffer).unwrap();
    let rest = input.len();
    assert!(read <= 2 && read + rest == n);
    if read == 2 {
        assert!(rest == 1);
    }
}
