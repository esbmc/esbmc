use std::io::Write;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut buffer = [0u8; 2];
    let mut out: &mut [u8] = &mut buffer;
    let written = out.write_all(&[1, 2, 3][..n]);
    assert!(written.is_ok());
}
