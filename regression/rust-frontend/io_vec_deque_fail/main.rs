use std::collections::VecDeque;
use std::io::{Read, Write};

fn main() {
    let mut queue = VecDeque::new();
    queue.write_all(&[1, esbmc::any_u8()]).unwrap();
    let mut buffer = [0u8; 3];
    assert!(queue.read(&mut buffer).unwrap() == 2);
    assert!(buffer[1] != 9);
}
