use std::io::{ErrorKind, Read, Result};

struct Source;
impl Read for Source {
    fn read(&mut self, _: &mut [u8]) -> Result<usize> {
        Err(ErrorKind::TimedOut.into())
    }
}

fn main() {
    let x = esbmc::any_u8();
    let e = Source.read_exact(&mut [0u8; 1]).unwrap_err();
    // The error of `read`, not the one of a source that ends.
    assert!(x != 7 || e.kind() == ErrorKind::UnexpectedEof);
}
