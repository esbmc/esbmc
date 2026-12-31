use std::io::{ErrorKind, Read};

fn main() {
    let mut text = String::from("a");
    let mut input: &[u8] = &[0xC3, 0xA9];
    assert!(input.read_to_string(&mut text).unwrap() == 2);
    assert!(text == "a\u{e9}" && input.is_empty());
    let mut input: &[u8] = &[b'c', 0xFF];
    match input.read_to_string(&mut text) {
        Ok(_) => unreachable!(),
        Err(e) => assert!(e.kind() == ErrorKind::InvalidData),
    }
    assert!(text.len() == 3 && input.len() == 2);
}
