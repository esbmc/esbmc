use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};

fn main() {
    let x = esbmc::any_u8();
    let mut queue = VecDeque::new();
    queue.write_all(&[x, 2, 3]).unwrap();
    let mut two = [0u8; 2];
    queue.read_exact(&mut two).unwrap();
    assert!(two == [x, 2] && queue.len() == 1);
    match queue.read_exact(&mut two) {
        Ok(()) => unreachable!(),
        Err(e) => assert!(e.kind() == ErrorKind::UnexpectedEof),
    }
}
