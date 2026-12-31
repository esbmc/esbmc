use std::io::{ErrorKind, Read};

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 3);
    let mut input: &[u8] = &[1, 2, 3][..n];
    let mut buffer = [0u8; 2];
    match input.read_exact(&mut buffer) {
        Ok(()) => assert!(n >= 2 && buffer == [1, 2] && input.len() == n - 2),
        Err(e) => {
            assert!(n < 2 && e.kind() == ErrorKind::UnexpectedEof);
            assert!(e.raw_os_error().is_none());
            // The input is consumed.
            assert!(input.is_empty());
        }
    }
}
