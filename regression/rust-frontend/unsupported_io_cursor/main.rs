use std::io::{Cursor, Read};

fn main() {
    let mut input = Cursor::new([1u8, 2]);
    let mut byte = [0u8; 1];
    input.read_exact(&mut byte).unwrap();
    assert!(input.position() == 1);
}
